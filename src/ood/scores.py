"""OOD scores. Convention: HIGHER score = more likely in-distribution."""
import numpy as np


def softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def msp_score(logits: np.ndarray) -> np.ndarray:
    """Maximum softmax probability (Hendrycks & Gimpel, 2017)."""
    return softmax(logits).max(axis=-1)


def max_logit_score(logits: np.ndarray) -> np.ndarray:
    """Maximum raw logit (Hendrycks et al., 2022)."""
    return logits.max(axis=-1)


def energy_score(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """Negative free energy, T * logsumexp(logits / T) (Liu et al., 2020)."""
    z = logits / temperature
    m = z.max(axis=-1)
    return temperature * (m + np.log(np.exp(z - m[..., None]).sum(axis=-1)))


def l2_normalize(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    return x / (np.linalg.norm(x, axis=-1, keepdims=True) + eps)


class Mahalanobis:
    """Class-conditional Gaussians with a shared covariance on embeddings (Lee et al., 2018).

    score(x) = -min_c (x - mu_c)^T Sigma^-1 (x - mu_c). Optionally L2-normalise features first.
    """

    def __init__(self, normalize: bool = False):
        self.normalize = normalize

    def _prep(self, feats: np.ndarray) -> np.ndarray:
        feats = np.asarray(feats, dtype=np.float64)
        return l2_normalize(feats) if self.normalize else feats

    def fit(self, feats: np.ndarray, labels: np.ndarray) -> "Mahalanobis":
        feats, labels = self._prep(feats), np.asarray(labels)
        self.classes = np.unique(labels)
        self.means = np.stack([feats[labels == c].mean(0) for c in self.classes])
        centered = feats - self.means[np.searchsorted(self.classes, labels)]
        cov = centered.T @ centered / len(feats)
        self.prec = np.linalg.pinv(cov, hermitian=True)
        return self

    def score(self, feats: np.ndarray, batch: int = 512) -> np.ndarray:
        feats = self._prep(feats)
        out = np.empty(len(feats))
        for i in range(0, len(feats), batch):
            d = feats[i : i + batch, None, :] - self.means[None]
            m = np.einsum("nkd,de,nke->nk", d, self.prec, d, optimize=True)
            out[i : i + batch] = -m.min(axis=1)
        return out

    def state(self) -> dict:
        return {"means": self.means, "prec": self.prec, "classes": self.classes,
                "normalize": np.array(self.normalize)}
