"""KS/PSI drift monitor over request-level input-mean summaries."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.stats import ks_2samp

REPO = Path(__file__).resolve().parents[2]
REFERENCE = REPO / "lab10" / "results" / "reference_input_means.json"
REQUESTS = REPO / "lab10" / "logs" / "requests.jsonl"
ALERTS = REPO / "lab10" / "logs" / "drift_alerts.jsonl"


def population_stability_index(reference: np.ndarray, recent: np.ndarray, bins: int = 10) -> float:
    edges = np.quantile(reference, np.linspace(0, 1, bins + 1))
    edges[0] -= 1e-9; edges[-1] += 1e-9
    expected = np.histogram(reference, bins=edges)[0].astype(float)
    observed = np.histogram(recent, bins=edges)[0].astype(float)
    expected = (expected + 1.0) / (expected.sum() + bins)
    observed = (observed + 1.0) / (observed.sum() + bins)
    return float(np.sum((observed - expected) * np.log(observed / expected)))


def evaluate_shift(reference: list[float], recent: list[float]) -> dict[str, float | bool | int]:
    ref = np.asarray(reference, dtype=np.float64)
    now = np.asarray(recent, dtype=np.float64)
    if ref.size < 2 or now.size < 2:
        raise ValueError("drift evaluation requires at least two reference and two recent values")
    p_value = float(ks_2samp(ref, now, alternative="two-sided", method="auto").pvalue)
    psi = population_stability_index(ref, now)
    return {"reference_count": int(ref.size), "recent_count": int(now.size), "ks_p_value": p_value,
            "psi": psi, "alert": bool(p_value < 0.01 or psi > 0.2)}


def recent_means(log_path: Path = REQUESTS, limit: int = 200) -> list[float]:
    if not log_path.exists():
        return []
    records = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return [float(row["input_mean"]) for row in records[-limit:] if "input_mean" in row]


def assess(reference_path: Path = REFERENCE, request_path: Path = REQUESTS, limit: int = 200) -> dict:
    reference = json.loads(reference_path.read_text(encoding="utf-8"))
    recent = recent_means(request_path, limit)
    result = evaluate_shift(reference["means"], recent)
    result["policy"] = "Retrain review after drift alerts on 3 consecutive days or measured accuracy drop >5%."
    if result["alert"]:
        ALERTS.parent.mkdir(parents=True, exist_ok=True)
        with ALERTS.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(result) + "\n")
    return result


if __name__ == "__main__":
    print(json.dumps(assess(), indent=2))
