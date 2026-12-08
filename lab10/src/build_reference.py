"""Create a non-identifying training-reference distribution for drift checks."""

import json
from pathlib import Path

from torchvision.datasets import FashionMNIST
from torchvision.transforms import ToTensor

REPO = Path(__file__).resolve().parents[2]
DATA = Path(__import__("os").environ.get("FASHION_MNIST_ROOT", REPO.parent / "data" / "fashion-mnist"))
dataset = FashionMNIST(DATA, train=True, download=True, transform=ToTensor())
means = [float(dataset[i][0].mean()) for i in range(5000)]
path = REPO / "lab10" / "results" / "reference_input_means.json"
path.parent.mkdir(parents=True, exist_ok=True)
path.write_text(json.dumps({"source": "first 5000 Fashion-MNIST training images", "means": means}, indent=2), encoding="utf-8")
print(path)
