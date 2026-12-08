"""FastAPI inference service for the Lab 08 distilled Fashion-MNIST model."""

from __future__ import annotations

import hashlib
import json
import os
import sys
import threading
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import List

import numpy as np
import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "lab07" / "src"))
from models import StudentCompactCNN  # noqa: E402

MODEL_PATH = Path(os.environ.get("MODEL_ARTIFACT_PATH", REPO / "lab08" / "results" / "deployment_model.pt"))
REQUEST_LOG = Path(os.environ.get("REQUEST_LOG_PATH", REPO / "lab10" / "logs" / "requests.jsonl"))
_write_lock = threading.Lock()


class PredictRequest(BaseModel):
    pixels: List[List[float]]


def load_model() -> torch.nn.Module:
    network = StudentCompactCNN()
    network.load_state_dict(torch.load(MODEL_PATH, map_location="cpu", weights_only=True))
    return network.eval()


def preprocess_pixels(pixels: list[list[float]]) -> torch.Tensor:
    array = np.asarray(pixels, dtype=np.float32)
    if array.shape != (28, 28):
        raise HTTPException(status_code=400, detail="pixels must have shape 28x28")
    if not np.isfinite(array).all():
        raise HTTPException(status_code=400, detail="pixels must contain only finite numbers")
    if array.min() < 0.0 or array.max() > 1.0:
        raise HTTPException(status_code=400, detail="pixel values must be normalized to [0, 1]")
    return torch.from_numpy(array).reshape(1, 1, 28, 28)


def write_request(payload: dict) -> None:
    REQUEST_LOG.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(payload, separators=(",", ":"), ensure_ascii=False)
    with _write_lock:
        with REQUEST_LOG.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.model = load_model()
    app.state.model_load_count = getattr(app.state, "model_load_count", 0) + 1
    app.state.loaded_at = datetime.now(timezone.utc).isoformat()
    yield
    app.state.model = None


app = FastAPI(title="Fashion-MNIST inference", version="1.0.0", lifespan=lifespan)


@app.get("/health")
def health() -> dict:
    ready = getattr(app.state, "model", None) is not None
    return {"status": "ok" if ready else "starting", "model_loaded": ready,
            "model_load_count": getattr(app.state, "model_load_count", 0)}


@app.post("/predict")
def predict(request: PredictRequest) -> dict:
    array = np.asarray(request.pixels, dtype=np.float32)
    tensor = preprocess_pixels(request.pixels)
    model = getattr(app.state, "model", None)
    if model is None:
        raise HTTPException(status_code=503, detail="model is not loaded")

    digest = hashlib.sha256(array.tobytes(order="C")).hexdigest()
    start = time.perf_counter_ns()
    with torch.inference_mode():
        logits = model(tensor)
        probabilities = torch.softmax(logits, dim=1)[0]
    elapsed_ms = (time.perf_counter_ns() - start) / 1e6
    prediction = int(probabilities.argmax().item())
    confidence = float(probabilities[prediction].item())
    write_request({"time": datetime.now(timezone.utc).isoformat(), "input_hash": digest,
                   "prediction": prediction, "confidence": confidence, "latency_ms": elapsed_ms,
                   "input_mean": float(array.mean())})
    return {"prediction": prediction, "probabilities": probabilities.tolist(), "confidence": confidence}
