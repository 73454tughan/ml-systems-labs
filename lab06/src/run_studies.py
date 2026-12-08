"""Reproducible Lab 06 training studies for the Lab 03 Fashion-MNIST CNN."""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import sys
import threading
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import mlflow
import psutil
import yaml
from torch.profiler import ProfilerActivity, profile, record_function
from torch.utils.data import DataLoader, Subset
from torchvision.datasets import FashionMNIST
from torchvision.transforms import ToTensor

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "lab03" / "src"))
from models.convnet import TughanConvNet  # noqa: E402


def seed_everything(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def read_config() -> dict[str, Any]:
    with (REPO / "lab06" / "config.yaml").open(encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle)
    candidate = (REPO / "lab06" / cfg["data_root"]).resolve()
    if not candidate.exists():
        candidate = Path(os.environ.get("FASHION_MNIST_ROOT", REPO.parent / "data" / "fashion-mnist"))
    cfg["resolved_data_root"] = str(candidate)
    return cfg


def make_data(cfg: dict[str, Any]) -> tuple[Subset, FashionMNIST]:
    root = cfg["resolved_data_root"]
    train = FashionMNIST(root=root, train=True, download=True, transform=ToTensor())
    test = FashionMNIST(root=root, train=False, download=True, transform=ToTensor())
    limit = min(int(cfg["train_subset"]), len(train))
    return Subset(train, range(limit)), test


def loader(data, batch_size: int, workers: int, seed: int, shuffle: bool) -> DataLoader:
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(
        data,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=workers,
        generator=generator,
        persistent_workers=workers > 0,
        pin_memory=False,
    )


def make_optimizer(name: str, params, lr: float, weight_decay: float):
    if name == "sgd":
        return torch.optim.SGD(params, lr=lr, momentum=0.9, weight_decay=weight_decay)
    return torch.optim.Adam(params, lr=lr, weight_decay=weight_decay)


def make_scheduler(name: str, optimizer):
    if name == "step":
        return torch.optim.lr_scheduler.StepLR(optimizer, step_size=3, gamma=0.5)
    if name == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=10)
    if name == "plateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", patience=1, factor=0.5)
    return None


@torch.no_grad()
def evaluate(model: nn.Module, data: FashionMNIST, batch_size: int = 512) -> tuple[float, float]:
    model.eval()
    loss_fn = nn.CrossEntropyLoss(reduction="sum")
    batches = loader(data, batch_size, 0, 0, False)
    correct = 0
    count = 0
    loss_total = 0.0
    for images, labels in batches:
        logits = model(images)
        loss_total += float(loss_fn(logits, labels))
        correct += int((logits.argmax(dim=1) == labels).sum())
        count += len(labels)
    return correct / max(1, count), loss_total / max(1, count)


def fit(
    model: nn.Module,
    train_data,
    test_data,
    *,
    epochs: int,
    batch_size: int,
    workers: int,
    seed: int,
    optimizer_name: str,
    lr: float,
    weight_decay: float = 0.0,
    schedule_name: str = "none",
    start_epoch: int = 0,
    optimizer=None,
    scheduler=None,
    profile_first_epoch: bool = False,
) -> tuple[list[dict[str, float]], Any, Any, dict[str, float] | None]:
    model.train()
    optimizer = optimizer or make_optimizer(optimizer_name, model.parameters(), lr, weight_decay)
    scheduler = scheduler or make_scheduler(schedule_name, optimizer)
    loss_fn = nn.CrossEntropyLoss()
    history: list[dict[str, float]] = []
    breakdown: dict[str, float] | None = None

    for epoch in range(start_epoch, start_epoch + epochs):
        model.train()
        sums = {"data": 0.0, "forward": 0.0, "backward": 0.0, "step": 0.0}
        seen = 0
        iterator = iter(loader(train_data, batch_size, workers, seed + epoch, True))
        measured_epoch = profile_first_epoch and epoch == start_epoch
        profiler = profile(activities=[ProfilerActivity.CPU], record_shapes=True) if measured_epoch else None
        if profiler:
            profiler.__enter__()
        next_start = time.perf_counter()
        while True:
            try:
                images, labels = next(iterator)
            except StopIteration:
                break
            sums["data"] += time.perf_counter() - next_start
            optimizer.zero_grad(set_to_none=True)
            t = time.perf_counter()
            if profiler:
                with record_function("forward_pass"):
                    logits = model(images)
                    loss = loss_fn(logits, labels)
            else:
                logits = model(images)
                loss = loss_fn(logits, labels)
            sums["forward"] += time.perf_counter() - t
            t = time.perf_counter()
            if profiler:
                with record_function("backward_pass"):
                    loss.backward()
            else:
                loss.backward()
            sums["backward"] += time.perf_counter() - t
            t = time.perf_counter()
            if profiler:
                with record_function("optimizer_step"):
                    optimizer.step()
            else:
                optimizer.step()
            sums["step"] += time.perf_counter() - t
            seen += len(labels)
            next_start = time.perf_counter()
        if profiler:
            profiler.__exit__(None, None, None)
            total = sum(sums.values()) or 1.0
            breakdown = {key + "_share": value / total for key, value in sums.items()}
            breakdown["total_epoch_sec"] = total
            operator_table = profiler.key_averages().table(sort_by="self_cpu_time_total", row_limit=20)
            (REPO / "lab06" / "results" / "profile_operators.txt").write_text(operator_table, encoding="utf-8")
        accuracy, val_loss = evaluate(model, test_data)
        metrics = {
            "epoch": float(epoch + 1),
            "accuracy": accuracy,
            "validation_loss": val_loss,
            "samples_per_sec": seen / max(sum(sums.values()), 1e-9),
            "seconds": sum(sums.values()),
        }
        history.append(metrics)
        if scheduler:
            scheduler.step(val_loss) if schedule_name == "plateau" else scheduler.step()
    return history, optimizer, scheduler, breakdown


def log_run(name: str, params: dict[str, Any], metrics: dict[str, float]) -> None:
    with mlflow.start_run(run_name=name):
        mlflow.log_params({key: value for key, value in params.items() if isinstance(value, (str, int, float, bool))})
        mlflow.log_metrics(metrics)


def save_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def save_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def sample_peak_rss(action):
    process = psutil.Process()
    stop = threading.Event()
    peak = [process.memory_info().rss]

    def poll() -> None:
        while not stop.wait(0.05):
            peak[0] = max(peak[0], process.memory_info().rss)

    sampler = threading.Thread(target=poll, daemon=True)
    sampler.start()
    try:
        result = action()
    finally:
        stop.set(); sampler.join()
        peak[0] = max(peak[0], process.memory_info().rss)
    return result, peak[0] / (1024 * 1024)


def accumulation_check(data) -> dict[str, float]:
    subset = Subset(data, range(min(1024, len(data))))
    base = TughanConvNet()
    state = base.state_dict()
    direct = TughanConvNet(); direct.load_state_dict(state)
    accumulated = TughanConvNet(); accumulated.load_state_dict(state)
    optimizer_a = torch.optim.SGD(direct.parameters(), lr=0.01)
    optimizer_b = torch.optim.SGD(accumulated.parameters(), lr=0.01)
    loss_fn = nn.CrossEntropyLoss()
    fixed = loader(subset, 256, 0, 123, False)
    for images, labels in fixed:
        optimizer_a.zero_grad(set_to_none=True)
        loss_fn(direct(images), labels).backward(); optimizer_a.step()
    micro = loader(subset, 64, 0, 123, False)
    optimizer_b.zero_grad(set_to_none=True)
    for index, (images, labels) in enumerate(micro, start=1):
        (loss_fn(accumulated(images), labels) / 4.0).backward()
        if index % 4 == 0:
            optimizer_b.step(); optimizer_b.zero_grad(set_to_none=True)
    difference = max(float((a - b).abs().max()) for a, b in zip(direct.parameters(), accumulated.parameters()))
    return {"emulated_batch": 256, "micro_batch": 64, "accumulation_steps": 4, "max_parameter_abs_difference": difference}


def resume_check(cfg, train_data, test_data) -> list[dict[str, float]]:
    checkpoint_path = (REPO / "lab06" / cfg["checkpoint"]).resolve()
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    model = TughanConvNet()
    optimizer = make_optimizer("adam", model.parameters(), 0.001, 0.0)
    first, optimizer, _, _ = fit(model, train_data, test_data, epochs=3, batch_size=128, workers=0,
                                  seed=cfg["seed"], optimizer_name="adam", lr=0.001,
                                  optimizer=optimizer, start_epoch=0)
    torch.save({"epoch": 3, "model": model.state_dict(), "optimizer": optimizer.state_dict(), "history": first}, checkpoint_path)
    resumed = TughanConvNet()
    resumed_optimizer = make_optimizer("adam", resumed.parameters(), 0.001, 0.0)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    resumed.load_state_dict(checkpoint["model"])
    resumed_optimizer.load_state_dict(checkpoint["optimizer"])
    later, _, _, _ = fit(resumed, train_data, test_data, epochs=2, batch_size=128, workers=0,
                          seed=cfg["seed"], optimizer_name="adam", lr=0.001,
                          optimizer=resumed_optimizer, start_epoch=3)
    return first + later


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-schedules", action="store_true", help="Run the shorter profiling studies only")
    args = parser.parse_args()
    cfg = read_config()
    seed_everything(int(cfg["seed"]))
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    result_dir = REPO / "lab06" / "results"
    result_dir.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri((REPO / "lab06" / "mlruns").as_uri())
    mlflow.set_experiment("Tughan Lab 06 training pipeline")
    train_data, test_data = make_data(cfg)

    # One profiled epoch, with explicit phase timers and a CPU operator trace.
    _, optimizer, _, breakdown = fit(TughanConvNet(), train_data, test_data, epochs=1,
        batch_size=int(cfg["batch_size"]), workers=0, seed=int(cfg["seed"]),
        optimizer_name=cfg["optimizer"], lr=float(cfg["learning_rate"]),
        weight_decay=float(cfg["weight_decay"]), profile_first_epoch=True)
    profile_payload = {"method": "wall-clock phase timing plus torch.profiler CPU trace", **(breakdown or {})}
    save_json(result_dir / "profile_breakdown.json", profile_payload)
    log_run("one-epoch-profiler", cfg, {k: v for k, v in profile_payload.items() if isinstance(v, float)})

    # Worker-count sweep uses the same fixed 16k subset and one pass per setting.
    worker_rows = []
    for workers in cfg["profile_workers"]:
        start = time.perf_counter()
        for _ in loader(train_data, 128, int(workers), int(cfg["seed"]), True):
            pass
        elapsed = time.perf_counter() - start
        worker_rows.append({"num_workers": int(workers), "seconds": elapsed, "samples_per_sec": len(train_data) / elapsed})
    save_csv(result_dir / "worker_sweep.csv", worker_rows)

    batch_rows = []
    for batch_size in cfg["profile_batches"]:
        model = TughanConvNet()
        start = time.perf_counter()
        (history, _, _, _), peak_mb = sample_peak_rss(lambda: fit(model, train_data, test_data,
            epochs=int(cfg["profile_epochs"]), batch_size=int(batch_size), workers=0,
            seed=int(cfg["seed"]), optimizer_name="adam", lr=float(cfg["learning_rate"]),
            weight_decay=float(cfg["weight_decay"])))
        elapsed = time.perf_counter() - start
        row = {"batch_size": int(batch_size), "epochs": int(cfg["profile_epochs"]),
               "samples_per_sec": len(train_data) * int(cfg["profile_epochs"]) / elapsed,
               "final_accuracy": history[-1]["accuracy"], "peak_memory_mb": peak_mb, "elapsed_sec": elapsed}
        batch_rows.append(row); log_run(f"batch-{batch_size}", row, {"accuracy": row["final_accuracy"], "samples_per_sec": row["samples_per_sec"]})
    save_csv(result_dir / "batch_size_sweep.csv", batch_rows)

    if not args.skip_schedules:
        schedule_rows = []
        for opt_name in ("sgd", "adam"):
            for schedule in ("step", "cosine", "plateau"):
                model = TughanConvNet()
                start = time.perf_counter()
                history, _, _, _ = fit(model, train_data, test_data, epochs=int(cfg["schedule_epochs"]),
                    batch_size=int(cfg["schedule_batch_size"]), workers=0, seed=int(cfg["seed"]),
                    optimizer_name=opt_name, lr=float(cfg["schedule_learning_rate"] if opt_name == "sgd" else cfg["learning_rate"]),
                    weight_decay=float(cfg["weight_decay"]), schedule_name=schedule)
                row = {"optimizer": opt_name, "scheduler": schedule, "epochs": int(cfg["schedule_epochs"]),
                       "final_accuracy": history[-1]["accuracy"], "final_val_loss": history[-1]["validation_loss"],
                       "elapsed_sec": time.perf_counter() - start}
                schedule_rows.append(row); log_run(f"{opt_name}-{schedule}", row, {"accuracy": row["final_accuracy"], "val_loss": row["final_val_loss"]})
        save_csv(result_dir / "optimizer_scheduler_sweep.csv", schedule_rows)

    accumulation = accumulation_check(train_data)
    save_json(result_dir / "gradient_accumulation.json", accumulation)
    resume_history = resume_check(cfg, train_data, test_data)
    save_json(result_dir / "resume_curve.json", resume_history)
    save_json(result_dir / "run_manifest.json", {"seed": cfg["seed"], "train_samples": len(train_data),
        "test_samples": len(test_data), "model": "TughanConvNet (Lab 03 best CNN)", "data_root": cfg["resolved_data_root"],
        "individual_project_proposal": "left untouched per request"})
    print(json.dumps({"profile": profile_payload, "workers": worker_rows,
                      "batch_study": batch_rows, "gradient_accumulation": accumulation,
                      "resume_final_accuracy": resume_history[-1]["accuracy"]}, indent=2))


if __name__ == "__main__":
    main()
