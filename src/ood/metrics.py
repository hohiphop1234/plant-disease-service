"""OOD detection metrics. Convention: higher score = more in-distribution (ID = positive)."""
import numpy as np


def _average_ranks(x: np.ndarray) -> np.ndarray:
    """1-based ranks with ties sharing their average rank (like scipy.stats.rankdata)."""
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(len(x), dtype=float)
    ranks[order] = np.arange(1, len(x) + 1)
    _, inv, counts = np.unique(x, return_inverse=True, return_counts=True)
    sums = np.bincount(inv, weights=ranks)
    return (sums / counts)[inv]


def auroc(id_scores, ood_scores) -> float:
    """Probability that a random ID sample scores higher than a random OOD sample."""
    id_scores, ood_scores = np.asarray(id_scores, float), np.asarray(ood_scores, float)
    n_id, n_ood = len(id_scores), len(ood_scores)
    ranks = _average_ranks(np.concatenate([id_scores, ood_scores]))
    return float((ranks[:n_id].sum() - n_id * (n_id + 1) / 2) / (n_id * n_ood))


def threshold_at_tpr(id_scores, tpr: float = 0.95) -> float:
    """Largest threshold that still accepts (score >= t) at least `tpr` of ID samples."""
    s = np.sort(np.asarray(id_scores, float))
    k = int(np.floor((1 - tpr) * len(s)))
    return float(s[min(k, len(s) - 1)])


def fpr_at_tpr(id_scores, ood_scores, tpr: float = 0.95) -> float:
    """Fraction of OOD samples accepted when the threshold keeps `tpr` of ID samples."""
    t = threshold_at_tpr(id_scores, tpr)
    return float(np.mean(np.asarray(ood_scores, float) >= t))


def summarize(id_scores, ood_scores) -> dict:
    return {
        "auroc": auroc(id_scores, ood_scores),
        "fpr_at_95_tpr": fpr_at_tpr(id_scores, ood_scores, 0.95),
        "n_id": int(len(id_scores)),
        "n_ood": int(len(ood_scores)),
    }
