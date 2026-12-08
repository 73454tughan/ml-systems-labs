"""Send shifted Fashion-MNIST inputs through TestClient and record a drift alert."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
from fastapi.testclient import TestClient
from torchvision.datasets import FashionMNIST
from torchvision.transforms import ToTensor

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "lab10" / "src"))
from api import app  # noqa: E402
from drift_monitor import assess  # noqa: E402


def main() -> None:
    data = FashionMNIST(REPO.parent / "data" / "fashion-mnist", train=False, download=True, transform=ToTensor())
    with TestClient(app) as client:
        for index in range(80):
            image, _ = data[index]
            shifted = torch.clamp(image + 0.25, 0, 1)[0].tolist()
            response = client.post("/predict", json={"pixels": shifted})
            response.raise_for_status()
    result = assess(limit=80)
    (REPO / "lab10" / "results" / "drift_demo.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
