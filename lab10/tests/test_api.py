import json
import sys
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient
from torchvision.datasets import FashionMNIST
from torchvision.transforms import ToTensor

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "lab10" / "src"))
from api import REQUEST_LOG, app, preprocess_pixels  # noqa: E402


def test_preprocessing_builds_normalized_nchw_tensor():
    tensor = preprocess_pixels(np.zeros((28, 28), dtype=np.float32).tolist())
    assert tuple(tensor.shape) == (1, 1, 28, 28)
    assert str(tensor.dtype) == "torch.float32"


def test_health_and_probabilities():
    with TestClient(app) as client:
        assert client.get("/health").json()["model_loaded"] is True
        sample = np.zeros((28, 28), dtype=np.float32).tolist()
        body = client.post("/predict", json={"pixels": sample})
        assert body.status_code == 200
        result = body.json()
        assert len(result["probabilities"]) == 10
        assert abs(sum(result["probabilities"]) - 1.0) < 1e-5
        loads = client.app.state.model_load_count
        client.post("/predict", json={"pixels": sample})
        assert client.app.state.model_load_count == loads


def test_invalid_shape_and_range_are_clear_400s():
    with TestClient(app) as client:
        short = client.post("/predict", json={"pixels": [[0.0] * 28 for _ in range(27)]})
        outside = client.post("/predict", json={"pixels": [[1.1] * 28 for _ in range(28)]})
        assert short.status_code == 400 and "28x28" in short.json()["detail"]
        assert outside.status_code == 400 and "[0, 1]" in outside.json()["detail"]


def test_regression_on_fixed_first_1000_test_images():
    with (REPO / "lab08" / "results" / "quantization_metrics.json").open(encoding="utf-8") as handle:
        expected = json.load(handle)["deployment_accuracy"]
    threshold = expected - 0.02
    dataset = FashionMNIST(REPO.parent / "data" / "fashion-mnist", train=False, download=True, transform=ToTensor())
    with TestClient(app) as client:
        model = client.app.state.model
        hits = 0
        for start in range(0, 1000, 100):
            images = [dataset[i][0] for i in range(start, start + 100)]
            labels = [dataset[i][1] for i in range(start, start + 100)]
            import torch
            with torch.inference_mode():
                prediction = model(torch.stack(images)).argmax(1).tolist()
            hits += sum(int(a == b) for a, b in zip(prediction, labels))
        observed = hits / 1000
        assert observed >= threshold, f"1000-image accuracy {observed:.4f} < threshold {threshold:.4f}"


def test_request_log_contains_hash_and_metrics():
    with TestClient(app) as client:
        client.post("/predict", json={"pixels": np.zeros((28, 28), dtype=np.float32).tolist()})
    last = json.loads(REQUEST_LOG.read_text(encoding="utf-8").splitlines()[-1])
    assert {"time", "input_hash", "prediction", "confidence", "latency_ms"} <= set(last)
    assert len(last["input_hash"]) == 64
