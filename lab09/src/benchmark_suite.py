"""Controlled latency, throughput, roofline, and energy study for Lab 09."""

from __future__ import annotations

import csv
import json
import os
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import cpuinfo
import numpy as np
import psutil
import torch
import torch.nn as nn
from codecarbon import OfflineEmissionsTracker as EmissionsTracker
from torch.utils.data import DataLoader, Subset
from torchvision.datasets import FashionMNIST
from torchvision.transforms import ToTensor

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "lab07" / "src"))
from models import StudentCompactCNN  # noqa: E402

OUT = ROOT / "lab09" / "results"
DATA = Path(os.environ.get("FASHION_MNIST_ROOT", ROOT.parent / "data" / "fashion-mnist"))


def load_model() -> nn.Module:
    model = StudentCompactCNN()
    model.load_state_dict(torch.load(ROOT / "lab08" / "results" / "deployment_model.pt",
                                     map_location="cpu", weights_only=True))
    return model.eval()


def timed_trials(predict, repeats: int = 100, warmups: int = 10) -> list[float]:
    with torch.inference_mode():
        for _ in range(warmups):
            predict()
        timings = []
        for _ in range(repeats):
            start = time.perf_counter_ns(); predict(); timings.append((time.perf_counter_ns() - start) / 1e6)
    return timings


def percentiles(values: list[float]) -> dict[str, float]:
    return {f"p{q}_ms": float(np.percentile(values, q)) for q in (50, 95, 99)} | {
        "mean_ms": float(np.mean(values)), "std_ms": float(np.std(values, ddof=1))}


def codecarbon_run(label: str, workload) -> dict[str, object]:
    tracker = None
    try:
        tracker = EmissionsTracker(project_name=f"Tughan-Lab09-{label}", output_dir=str(OUT),
                                   output_file=f"{label}_emissions.csv", country_iso_code="POL",
                                   measure_power_secs=1, log_level="error")
        tracker.start(); duration = workload(); kg = tracker.stop()
        row = {}
        csv_path = OUT / f"{label}_emissions.csv"
        if csv_path.exists():
            with csv_path.open(encoding="utf-8") as handle:
                entries = list(csv.DictReader(handle))
            if entries:
                last = entries[-1]
                row = {"energy_kwh": float(last.get("energy_consumed", 0) or 0),
                       "cpu_energy_kwh": float(last.get("cpu_energy", 0) or 0),
                       "emissions_kg": float(last.get("emissions", 0) or 0)}
        row.update({"tracker_emissions_kg": float(kg or 0), "workload_seconds": float(duration), "status": "measured"})
        return row
    except Exception as exc:
        if tracker is not None:
            try: tracker.stop()
            except Exception: pass
        return {"status": "unavailable", "reason": type(exc).__name__}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(42); torch.set_num_threads(1)
    model = load_model()
    test = FashionMNIST(DATA, train=False, download=True, transform=ToTensor())
    train = FashionMNIST(DATA, train=True, download=True, transform=ToTensor())
    probe = test[0][0].unsqueeze(0)
    protocol = {
        "workload": "single-image Fashion-MNIST inference with the distilled StudentCompactCNN",
        "warmup_calls": 10, "latency_repetitions": 100, "seed": 42,
        "conditions": "CPU, one PyTorch intra-op thread, laptop on AC power; IDE and other applications remained open, so background load may affect timings",
        "test_images": len(test), "batch_throughput_repetitions": 20,
    }
    (ROOT / "lab09" / "benchmark_protocol.md").write_text(
        "# Benchmark protocol\n\n" + "\n".join(f"- **{k.replace('_',' ').title()}:** {v}" for k,v in protocol.items()) +
        "\n\nThe protocol is saved before the measurements in `results/`.\n", encoding="utf-8")

    # Single-image latency distribution and histogram.
    torch_latencies = timed_trials(lambda: model(probe))
    latency = percentiles(torch_latencies)
    fig, axis = plt.subplots(figsize=(7, 4), dpi=180)
    axis.hist(torch_latencies, bins=24, color="#377eb8", edgecolor="white")
    axis.set(title="Tughan Lab 09: single-image inference latency", xlabel="Latency (ms)", ylabel="Count")
    fig.tight_layout(); fig.savefig(OUT / "latency_histogram.png"); plt.close(fig)

    # Batch throughput: replay the same fixed batch to isolate the serving kernel.
    batch_rows = []
    for batch_size in (1, 2, 4, 8, 16, 32, 64, 128):
        sample = test[0][0].unsqueeze(0).repeat(batch_size, 1, 1, 1)
        times = timed_trials(lambda: model(sample), repeats=20)
        batch_rows.append({"batch_size": batch_size, "median_ms": float(np.median(times)),
                           "throughput_images_s": batch_size / (float(np.median(times)) / 1000)})
    with (OUT / "batch_throughput.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(batch_rows[0])); writer.writeheader(); writer.writerows(batch_rows)

    # CPU thread scaling uses three independent 100-call trials at each setting.
    available = os.cpu_count() or 1
    thread_grid = sorted(set((1, 2, 4, 8, available)))
    thread_rows = []
    base_p50 = None
    for count in thread_grid:
        torch.set_num_threads(count)
        trials = [float(np.percentile(timed_trials(lambda: model(probe)), 50)) for _ in range(3)]
        mean = float(np.mean(trials)); std = float(np.std(trials, ddof=1))
        base_p50 = base_p50 or mean
        thread_rows.append({"threads": count, "p50_ms_mean": mean, "p50_ms_std": std,
                            "speedup": base_p50 / mean, "ideal_linear": count / thread_grid[0]})
    torch.set_num_threads(1)
    with (OUT / "thread_scaling.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(thread_rows[0])); writer.writeheader(); writer.writerows(thread_rows)

    # Matrix multiply and streaming add supply arithmetic-intensity evidence.
    roofline_rows = []
    for n in (128, 256, 512, 1024, 2048):
        a = torch.randn(n, n); b = torch.randn(n, n)
        for _ in range(2): torch.mm(a, b)
        runs = []
        for _ in range(5):
            start = time.perf_counter(); torch.mm(a, b); runs.append(time.perf_counter() - start)
        seconds = float(np.median(runs))
        roofline_rows.append({"workload": f"matmul-{n}", "size": n, "seconds": seconds,
                              "achieved_gflops": (2 * n ** 3 / seconds) / 1e9})
    count = 8_000_000
    left = torch.rand(count); right = torch.rand(count)
    add_runs = []
    for _ in range(4): left + right
    for _ in range(20):
        start = time.perf_counter(); result = left + right; add_runs.append(time.perf_counter() - start)
    add_time = float(np.median(add_runs))
    roofline_rows.append({"workload": "elementwise-add", "size": count, "seconds": add_time,
                          "achieved_gflops": None, "bandwidth_gb_s": 3 * 4 * count / add_time / 1e9})
    with (OUT / "roofline.csv").open("w", newline="", encoding="utf-8") as file:
        fields = list(dict.fromkeys(key for row in roofline_rows for key in row))
        writer = csv.DictWriter(file, fieldnames=fields); writer.writeheader(); writer.writerows(roofline_rows)

    # ONNX Runtime comparison repeats the exact same input and warm-up schedule.
    import onnxruntime as ort
    session = ort.InferenceSession(str(ROOT / "lab08" / "results" / "deployment_model.onnx"),
                                  providers=["CPUExecutionProvider"])
    def ort_predict():
        return session.run(["logits"], {"image": probe.numpy()})[0]
    torch_repetitions = [float(np.median(timed_trials(lambda: model(probe)))) for _ in range(3)]
    ort_repetitions = [float(np.median(timed_trials(ort_predict))) for _ in range(3)]
    variation = float(np.sqrt(np.var(torch_repetitions, ddof=1) + np.var(ort_repetitions, ddof=1)))
    runtime_comparison = {"pytorch_trial_p50_ms": torch_repetitions, "onnx_trial_p50_ms": ort_repetitions,
                          "pytorch_mean_ms": float(np.mean(torch_repetitions)), "onnx_mean_ms": float(np.mean(ort_repetitions)),
                          "difference_ms": abs(float(np.mean(torch_repetitions) - np.mean(ort_repetitions))),
                          "pooled_trial_variation_ms": variation,
                          "difference_exceeds_run_variation": abs(float(np.mean(torch_repetitions) - np.mean(ort_repetitions))) > variation}

    # CodeCarbon tracks one full subset training epoch and one full test-set inference pass.
    train_subset = Subset(train, range(min(16000, len(train))))
    def training_epoch() -> float:
        candidate = load_model().train(); optimizer = torch.optim.SGD(candidate.parameters(), lr=1e-3)
        criterion = nn.CrossEntropyLoss(); start = time.perf_counter()
        for images, labels in DataLoader(train_subset, batch_size=128, shuffle=False):
            optimizer.zero_grad(set_to_none=True); criterion(candidate(images), labels).backward(); optimizer.step()
        return time.perf_counter() - start
    training_carbon = codecarbon_run("training", training_epoch)
    def inference_pass() -> float:
        candidate = load_model().eval(); start = time.perf_counter()
        with torch.inference_mode():
            for images, _ in DataLoader(test, batch_size=256, shuffle=False): candidate(images)
        return time.perf_counter() - start
    inference_carbon = codecarbon_run("inference", inference_pass)

    cpu_info = {"name": cpuinfo.get_cpu_info().get("brand_raw", platform_cpu()), "physical_cores": psutil.cpu_count(logical=False), "logical_cores": available,
                "intel_ark_peak_note": "Intel lists 6 P-cores / 8 E-cores and 5.00/3.80 GHz turbo, not a direct FLOP/s value. Nominal P-core AVX2 FP32 estimate: 6 x 5 GHz x 32 FLOP/cycle = 960 GFLOP/s; AVX frequency and power limits make this an upper-bound estimate."}
    summary = {"protocol": protocol, "cpu": cpu_info, "single_image_latency": latency,
               "batch_throughput": batch_rows, "thread_scaling": thread_rows, "roofline": roofline_rows,
               "runtime_comparison": runtime_comparison,
               "carbon_estimates": {"training": training_carbon, "inference": inference_carbon}}
    (OUT / "benchmark_results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    fig, axis = plt.subplots(figsize=(7, 4), dpi=180)
    axis.plot([r["batch_size"] for r in batch_rows], [r["throughput_images_s"] for r in batch_rows], "o-")
    axis.set_xscale("log", base=2); axis.set(title="Tughan Lab 09: batch throughput", xlabel="Batch size", ylabel="Images / second")
    axis.grid(alpha=0.25); fig.tight_layout(); fig.savefig(OUT / "batch_throughput.png"); plt.close(fig)
    print(json.dumps(summary, indent=2))


def platform_cpu() -> str:
    import platform
    return platform.processor() or "unknown CPU"


if __name__ == "__main__":
    main()
