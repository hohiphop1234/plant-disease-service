"""Torch-free metrics (testable in CI without PyTorch)."""
import numpy as np


def accuracy(y_true, y_pred) -> float:
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    return float((y_true == y_pred).mean())


def per_class_f1(y_true, y_pred) -> dict[int, float]:
    """F1 per class over the union of labels seen in y_true and y_pred (as sklearn does)."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    out = {}
    for c in np.union1d(y_true, y_pred):
        tp = int(((y_true == c) & (y_pred == c)).sum())
        fp = int(((y_true != c) & (y_pred == c)).sum())
        fn = int(((y_true == c) & (y_pred != c)).sum())
        denom = 2 * tp + fp + fn
        out[int(c)] = 2 * tp / denom if denom else 0.0
    return out


def macro_f1(y_true, y_pred) -> float:
    return float(np.mean(list(per_class_f1(y_true, y_pred).values())))


def summarize(y_true, y_pred) -> dict:
    return {
        "accuracy": accuracy(y_true, y_pred),
        "macro_f1": macro_f1(y_true, y_pred),
        "n": int(len(y_true)),
    }


def to_markdown(results: dict) -> str:
    """Table of metrics per dataset, plus the gap between the first two (PV vs PD)."""
    rows = ["| Dataset | N | Accuracy | Macro-F1 |", "|---|---|---|---|"]
    for name, m in results.items():
        rows.append(f"| {name} | {m['n']} | {m['accuracy']:.4f} | {m['macro_f1']:.4f} |")
    if len(results) >= 2:
        a, b = list(results.values())[:2]
        rows.append(
            f"| **gap (first - second)** | | {a['accuracy'] - b['accuracy']:+.4f} "
            f"| {a['macro_f1'] - b['macro_f1']:+.4f} |"
        )
    return "\n".join(rows)
