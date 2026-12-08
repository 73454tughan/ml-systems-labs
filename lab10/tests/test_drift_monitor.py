import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "lab10" / "src"))
from drift_monitor import evaluate_shift  # noqa: E402


def test_shifted_distribution_triggers_alert():
    reference = np.linspace(0.1, 0.35, 1000).tolist()
    shifted = np.linspace(0.55, 0.85, 100).tolist()
    result = evaluate_shift(reference, shifted)
    assert result["alert"] is True
    assert result["ks_p_value"] < 0.01 or result["psi"] > 0.2
