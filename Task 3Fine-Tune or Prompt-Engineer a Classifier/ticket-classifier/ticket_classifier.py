"""
ticket_classifier.py
====================
Production classifier for customer-support ticket triage.

Model choice: TF-IDF (char + word n-grams) → LinearSVC
See ANSWERS.md for the full latency / throughput justification.
"""

from __future__ import annotations

import json
import pathlib
import pickle
import time
from typing import Literal

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV

LABELS = ("billing", "technical_issue", "feature_request", "complaint", "other")
Label = Literal["billing", "technical_issue", "feature_request", "complaint", "other"]

_MODEL_PATH = pathlib.Path(__file__).parent / "models" / "classifier.pkl"


# ---------------------------------------------------------------------------
# Build / train
# ---------------------------------------------------------------------------

def build_pipeline() -> Pipeline:
    """
    Two-stream TF-IDF (word uni+bigrams + character 3-5grams) fed into LinearSVC.

    LinearSVC is the right tool here because:
      - Fits in <1 s on 1 000 examples on a single CPU core.
      - Inference is a dot-product: microseconds per ticket.
      - Char n-grams handle typos and domain jargon well.
    """
    word_vec = TfidfVectorizer(
        analyzer="word",
        ngram_range=(1, 2),
        min_df=2,
        sublinear_tf=True,
        max_features=20_000,
    )
    char_vec = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 5),
        min_df=3,
        sublinear_tf=True,
        max_features=30_000,
    )

    from sklearn.pipeline import FeatureUnion

    union = FeatureUnion([("word", word_vec), ("char", char_vec)])

    # CalibratedClassifierCV wraps LinearSVC to emit probabilities.
    svc = CalibratedClassifierCV(LinearSVC(C=0.5, max_iter=2000), cv=3)

    return Pipeline([("features", union), ("clf", svc)])


def train(train_path: str | pathlib.Path = "data/train.json") -> Pipeline:
    data = json.loads(pathlib.Path(train_path).read_text())
    texts = [d["text"] for d in data]
    labels = [d["label"] for d in data]

    pipeline = build_pipeline()
    t0 = time.perf_counter()
    pipeline.fit(texts, labels)
    elapsed = time.perf_counter() - t0
    print(f"Training complete in {elapsed:.2f}s  ({len(texts)} examples)")

    _MODEL_PATH.parent.mkdir(exist_ok=True)
    with open(_MODEL_PATH, "wb") as f:
        pickle.dump(pipeline, f)
    print(f"Model saved → {_MODEL_PATH}")
    return pipeline


# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------

def load_model() -> Pipeline:
    with open(_MODEL_PATH, "rb") as f:
        return pickle.load(f)


def predict(text: str, model: Pipeline | None = None) -> Label:
    """Classify a single ticket text. Loads model from disk if not provided."""
    if model is None:
        model = load_model()
    result = model.predict([text])[0]
    return result  # type: ignore[return-value]


def predict_batch(texts: list[str], model: Pipeline | None = None) -> list[Label]:
    if model is None:
        model = load_model()
    return model.predict(texts).tolist()  # type: ignore[return-value]


def predict_with_proba(text: str, model: Pipeline | None = None) -> dict:
    if model is None:
        model = load_model()
    proba = model.predict_proba([text])[0]
    classes = model.classes_
    label = classes[np.argmax(proba)]
    return {
        "label": label,
        "confidence": float(np.max(proba)),
        "scores": {c: float(p) for c, p in zip(classes, proba)},
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys

    cmd = sys.argv[1] if len(sys.argv) > 1 else "train"
    if cmd == "train":
        train()
    elif cmd == "predict":
        text = " ".join(sys.argv[2:]) or "Test ticket text"
        m = load_model()
        result = predict_with_proba(text, m)
        print(result)
    else:
        print("Usage: python ticket_classifier.py [train|predict <text>]")
