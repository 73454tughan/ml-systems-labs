"""Manual quantization, PTQ, and ONNX export for Lab 07 Fashion-MNIST models."""

from __future__ import annotations

import copy
import csv
import io
import json
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.ao.quantization import get_default_qconfig_mapping, quantize_dynamic
from torch.ao.quantization.quantize_fx import convert_fx, prepare_fx
from torch.utils.data import DataLoader, Subset
from torchvision.datasets import FashionMNIST
from torchvision.transforms import ToTensor

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "lab07" / "src"))
from models import OversizedBaselineCNN, StudentCompactCNN  # noqa: E402

RESULTS = ROOT / "lab08" / "results"
DATA_ROOT = Path(__import__("os").environ.get("FASHION_MNIST_ROOT", ROOT.parent / "data" / "fashion-mnist"))


def load_weights(model: nn.Module, filename: str) -> nn.Module:
    state = torch.load(ROOT / "lab07" / "results" / filename, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    return model.eval()


def test_loader():
    dataset = FashionMNIST(DATA_ROOT, train=False, download=True, transform=ToTensor())
    return DataLoader(dataset, batch_size=256, shuffle=False), dataset


@torch.inference_mode()
def accuracy(model: nn.Module, batches: DataLoader) -> float:
    model.eval()
    hits = total = 0
    for images, labels in batches:
        hits += int((model(images).argmax(1) == labels).sum())
        total += len(labels)
    return hits / total


def latency_ms(model: nn.Module, sample: torch.Tensor) -> float:
    model.eval()
    values = []
    with torch.inference_mode():
        for _ in range(10):
            model(sample)
        for _ in range(100):
            start = time.perf_counter_ns(); model(sample); values.append((time.perf_counter_ns() - start) / 1e6)
    return float(np.percentile(values, 50))


def serialized_size(model: nn.Module) -> int:
    buffer = io.BytesIO()
    torch.save(model.state_dict(), buffer)
    return buffer.tell()


def manual_roundtrip(weight: torch.Tensor, bits: int, per_channel: bool) -> float:
    qmax = (1 << (bits - 1)) - 1
    qmin = -(1 << (bits - 1))
    if per_channel and weight.ndim > 1:
        axes = tuple(range(1, weight.ndim))
        scale = weight.abs().amax(dim=axes, keepdim=True).clamp_min(1e-12) / qmax
    else:
        scale = weight.abs().max().clamp_min(1e-12) / qmax
    quantized = torch.round(weight / scale).clamp(qmin, qmax)
    restored = quantized * scale
    return float(torch.mean((weight - restored) ** 2))


def export_onnx(model: nn.Module, destination: Path, sample: torch.Tensor) -> dict[str, float]:
    model.eval()
    with torch.inference_mode():
        reference = model(sample).numpy()
        torch.onnx.export(model, sample, str(destination), input_names=["image"], output_names=["logits"],
                          opset_version=17, dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}},
                          dynamo=False)
    import onnxruntime as ort
    session = ort.InferenceSession(str(destination), providers=["CPUExecutionProvider"])
    ort_logits = session.run(["logits"], {"image": sample.numpy()})[0]
    return {"max_abs_difference": float(np.max(np.abs(reference - ort_logits))),
            "within_1e-4": bool(np.allclose(reference, ort_logits, atol=1e-4, rtol=0.0))}


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(42); torch.set_num_threads(1)
    batches, test_data = test_loader()
    train_data = FashionMNIST(DATA_ROOT, train=True, download=True, transform=ToTensor())
    teacher = load_weights(OversizedBaselineCNN(), "teacher_baseline_dense.pt")
    pruned = load_weights(OversizedBaselineCNN(), "global_s50_dense.pt")
    student = load_weights(StudentCompactCNN(), "student_distilled_dense.pt")
    example = test_data[0][0].unsqueeze(0)

    # Symmetric signed fake quantization uses zero-point zero and max(abs(W))/qmax.
    tensor = teacher.features[0].weight.detach().cpu()
    error_rows = []
    for bits in (8, 4, 2):
        error_rows.append({"bits": bits, "per_tensor_mse": manual_roundtrip(tensor, bits, False),
                           "per_channel_mse": manual_roundtrip(tensor, bits, True)})

    backend = "qnnpack" if "qnnpack" in torch.backends.quantized.supported_engines and not any(
        s in __import__("platform").machine().lower() for s in ("x86", "amd64", "intel", "amd")) else "fbgemm"
    if backend not in torch.backends.quantized.supported_engines:
        backend = "x86" if "x86" in torch.backends.quantized.supported_engines else torch.backends.quantized.supported_engines[0]
    torch.backends.quantized.engine = backend
    dynamic_teacher = quantize_dynamic(copy.deepcopy(teacher), {nn.Linear}, dtype=torch.qint8, inplace=False).eval()
    dynamic_pruned = quantize_dynamic(copy.deepcopy(pruned), {nn.Linear}, dtype=torch.qint8, inplace=False).eval()
    dynamic_student = quantize_dynamic(copy.deepcopy(student), {nn.Linear}, dtype=torch.qint8, inplace=False).eval()

    # FX graph-mode PTQ fuses supported Conv/BN/activation patterns and observes 500 random train images.
    static_source = copy.deepcopy(teacher).eval()
    qconfig = get_default_qconfig_mapping(backend)
    prepared = prepare_fx(static_source, qconfig, (example,))
    generator = torch.Generator().manual_seed(42)
    calibration_ids = torch.randperm(len(train_data), generator=generator)[:500].tolist()
    calibration = DataLoader(Subset(train_data, calibration_ids), batch_size=32, shuffle=False)
    with torch.inference_mode():
        for images, _ in calibration:
            prepared(images)
    static_teacher = convert_fx(prepared).eval()

    variants = [
        ("baseline", teacher), ("pruned", pruned), ("distilled", student),
        ("dynamic_quant", dynamic_teacher), ("static_quant", static_teacher),
        ("pruned_plus_dynamic", dynamic_pruned), ("distilled_plus_dynamic", dynamic_student),
    ]
    comparisons = []
    for label, model in variants:
        row = {"variant": label, "accuracy": accuracy(model, batches),
               "latency_p50_ms": latency_ms(model, example), "serialized_bytes": serialized_size(model),
               "backend": backend if ("dynamic" in label or "static" in label) else "fp32"}
        comparisons.append(row)
        if label in {"dynamic_quant", "static_quant", "pruned_plus_dynamic", "distilled_plus_dynamic"}:
            torch.save(model.state_dict(), RESULTS / f"{label}.pt")

    # The small distilled student is the selected portable FP32 artifact for the API lab.
    deployment_path = RESULTS / "deployment_model.pt"
    torch.save(student.state_dict(), deployment_path)
    deployment_accuracy = next(row["accuracy"] for row in comparisons if row["variant"] == "distilled")
    (RESULTS / "model_config.json").write_text(json.dumps({"class": "StudentCompactCNN", "module": "models",
        "artifact": "deployment_model.pt", "accuracy": deployment_accuracy}, indent=2), encoding="utf-8")
    onnx_result = export_onnx(student, RESULTS / "deployment_model.onnx", example)

    report = {"dataset": "Fashion-MNIST", "test_samples": len(test_data), "calibration_samples": 500,
              "backend": backend, "quantization_error": error_rows, "variants": comparisons,
              "deployment_model": "distilled FP32 StudentCompactCNN", "deployment_accuracy": deployment_accuracy,
              "onnx_validation": onnx_result, "onnx_bytes": (RESULTS / "deployment_model.onnx").stat().st_size}
    (RESULTS / "quantization_metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    with (RESULTS / "variant_comparison.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(comparisons[0])); writer.writeheader(); writer.writerows(comparisons)

    fig, axis = plt.subplots(figsize=(8, 5), dpi=180)
    for row in comparisons:
        axis.scatter(row["latency_p50_ms"], row["accuracy"] * 100, s=max(30, row["serialized_bytes"] / 25000), alpha=0.75)
        axis.annotate(row["variant"], (row["latency_p50_ms"], row["accuracy"] * 100), xytext=(4, 4), textcoords="offset points", fontsize=8)
    axis.set_xlabel("Single-image p50 latency (ms; lower is better)"); axis.set_ylabel("Test accuracy (%)")
    axis.set_title("Tughan Lab 08: accuracy / latency / serialized size")
    axis.grid(alpha=0.25); fig.tight_layout(); fig.savefig(RESULTS / "accuracy_latency_size.png"); plt.close(fig)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
