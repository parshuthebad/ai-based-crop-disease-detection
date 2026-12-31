"""Shared inference layer used by the FastAPI and Flask servers."""
from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from ml.preprocess import preprocess
from ml.remedies import REMEDIES

BASE_DIR = Path(__file__).resolve().parents[1]
MODEL_PATH = Path(os.getenv("MODEL_PATH", str(BASE_DIR / "ml/models/crop_model.keras")))
CLASS_PATH = Path(os.getenv("CLASS_PATH", str(BASE_DIR / "ml/models/class_names.json")))


@lru_cache(maxsize=1)
def load_class_names() -> list[str]:
    if not CLASS_PATH.is_file():
        raise FileNotFoundError(f"Class labels not found at {CLASS_PATH}. Train/export the model artifacts first.")
    with CLASS_PATH.open(encoding="utf-8") as fh:
        labels = json.load(fh)
    if not isinstance(labels, list) or not labels or not all(isinstance(label, str) for label in labels):
        raise ValueError("class_names.json must contain a non-empty JSON array of class-name strings.")
    return labels


@lru_cache(maxsize=1)
def load_model():
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"Model not found at {MODEL_PATH}. Train it with ml/train_tensorflow.py.")
    import tensorflow as tf  # Lazy import keeps health checks lightweight.
    return tf.keras.models.load_model(MODEL_PATH)


def split_label(label: str) -> tuple[str, str]:
    crop, separator, condition = label.partition("___")
    if not separator:
        return label.replace("_", " ").strip(), "unknown"
    return crop.replace("_", " ").strip(), condition.replace("_", " ").strip()


def predict(image_bytes: bytes, top_k: int = 3) -> dict[str, Any]:
    if not image_bytes:
        raise ValueError("The uploaded image is empty.")
    if not isinstance(top_k, int) or top_k < 1:
        raise ValueError("top_k must be a positive integer.")

    input_tensor = preprocess(image_bytes)
    probabilities = np.asarray(load_model().predict(input_tensor, verbose=0))[0]
    class_names = load_class_names()
    if probabilities.ndim != 1 or len(probabilities) != len(class_names):
        raise ValueError("Model output count does not match ml/models/class_names.json.")
    if not np.all(np.isfinite(probabilities)):
        raise ValueError("Model returned invalid confidence values.")

    order = np.argsort(probabilities)[::-1][:min(top_k, len(class_names))]
    top = [
        {"label": class_names[int(index)], "confidence": round(float(probabilities[index]), 4)}
        for index in order
    ]
    crop, condition = split_label(top[0]["label"])
    return {
        "crop": crop,
        "condition": condition,
        "healthy": condition.lower() == "healthy",
        "confidence": top[0]["confidence"],
        "remedy": REMEDIES.get(top[0]["label"], REMEDIES["default"]),
        "alternatives": top[1:],
    }
