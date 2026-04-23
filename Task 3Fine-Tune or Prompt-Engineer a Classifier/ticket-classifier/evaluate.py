"""
evaluate.py
===========
Evaluates the trained classifier on the held-out eval set.
Reports accuracy, per-class F1, and a confusion matrix.
"""

from __future__ import annotations

import json
import pathlib
import time

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)

from ticket_classifier import LABELS, load_model, predict_batch

EVAL_PATH = pathlib.Path("data/eval.json")


def run_evaluation(verbose: bool = True) -> dict:
    data = json.loads(EVAL_PATH.read_text())
    texts = [d["text"] for d in data]
    y_true = [d["label"] for d in data]

    model = load_model()

    # Measure latency
    t0 = time.perf_counter()
    y_pred = predict_batch(texts, model)
    total_ms = (time.perf_counter() - t0) * 1000
    per_ticket_ms = total_ms / len(texts)

    acc = accuracy_score(y_true, y_pred)
    report = classification_report(y_true, y_pred, labels=list(LABELS), output_dict=True)
    cm = confusion_matrix(y_true, y_pred, labels=list(LABELS))

    if verbose:
        print("=" * 60)
        print(f"EVALUATION  —  {len(texts)} examples")
        print("=" * 60)
        print(f"\nOverall accuracy:  {acc:.4f}  ({acc * 100:.1f}%)")
        print(f"Batch inference:   {total_ms:.1f}ms total  |  {per_ticket_ms:.2f}ms per ticket\n")

        print("Per-class metrics:")
        print(f"{'Class':<20} {'Precision':>10} {'Recall':>10} {'F1':>10} {'Support':>10}")
        print("-" * 60)
        for label in LABELS:
            r = report[label]
            print(
                f"{label:<20} {r['precision']:>10.3f} {r['recall']:>10.3f} "
                f"{r['f1-score']:>10.3f} {int(r['support']):>10}"
            )
        print("-" * 60)
        macro = report["macro avg"]
        print(
            f"{'macro avg':<20} {macro['precision']:>10.3f} {macro['recall']:>10.3f} "
            f"{macro['f1-score']:>10.3f}"
        )

        print("\nConfusion matrix (rows=true, cols=predicted):")
        col_w = 16
        header = " " * 22 + "".join(f"{l[:14]:>{col_w}}" for l in LABELS)
        print(header)
        for i, row_label in enumerate(LABELS):
            row = "".join(f"{cm[i, j]:>{col_w}}" for j in range(len(LABELS)))
            print(f"{row_label:<22}{row}")

        # Identify worst confusion pair
        cm_off = cm.copy()
        np.fill_diagonal(cm_off, 0)
        idx = np.unravel_index(np.argmax(cm_off), cm_off.shape)
        worst_true = LABELS[idx[0]]
        worst_pred = LABELS[idx[1]]
        count = cm_off[idx]
        print(f"\nMost confused pair: true='{worst_true}' → predicted='{worst_pred}'  ({count} times)")

    return {
        "accuracy": acc,
        "per_class": {label: report[label] for label in LABELS},
        "confusion_matrix": cm.tolist(),
        "per_ticket_ms": per_ticket_ms,
    }


if __name__ == "__main__":
    run_evaluation(verbose=True)
