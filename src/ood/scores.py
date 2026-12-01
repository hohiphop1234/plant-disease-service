"""OOD scores. Convention: HIGHER score = more likely in-distribution."""
import numpy as np


def softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def msp_score(logits: np.ndarray) -> np.ndarray:
    return softmax(logits).max(axis=-1)


def energy_score(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """Negative free energy: T * logsumexp(logits / T)."""
    z = logits / temperature
    m = z.max(axis=-1)
    return temperature * (m + np.log(np.exp(z - m[..., None]).sum(axis=-1)))


class Mahalanobis:
    """Class-conditional Gaussians with shared covariance on embeddings (week 7)."""

    def fit(self, feats: np.ndarray, labels: np.ndarray) -> "Mahalanobis":
        self.classes = np.unique(labels)
        self.means = np.stack([feats[labels == c].mean(0) for c in self.classes])
        centered = feats - self.means[np.searchsorted(self.classes, labels)]
        cov = centered.T @ centered / len(feats)
        self.prec = np.linalg.pinv(cov)
        return self

    def score(self, feats: np.ndarray) -> np.ndarray:
        d = feats[:, None, :] - self.means[None]
        m = np.einsum("nkd,de,nke->nk", d, self.prec, d)
        return -m.min(axis=1)
