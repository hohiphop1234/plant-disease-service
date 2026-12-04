"""Classifier + Mahalanobis OOD head in one module, so a single ONNX file returns both
`logits` and `ood_score` (higher = more in-distribution).

Mahalanobis on L2-normalised penultimate features (week 7's best method):
    m_k(f) = (f - mu_k)^T P (f - mu_k) = f^T P f - 2 f^T P mu_k + mu_k^T P mu_k
    ood_score = -min_k m_k
The expanded form avoids a (batch, classes, dim) tensor and exports as plain MatMuls.
"""
import numpy as np
import torch
import torch.nn as nn


class ClassifierWithOOD(nn.Module):
    def __init__(self, resnet: nn.Module, means: np.ndarray, prec: np.ndarray):
        super().__init__()
        self.body = nn.Sequential(*list(resnet.children())[:-1])  # up to global avgpool
        self.fc = resnet.fc
        p = torch.as_tensor(prec, dtype=torch.float32)
        mu = torch.as_tensor(means, dtype=torch.float32)
        self.register_buffer("prec", p)
        self.register_buffer("prec_mu", p @ mu.T)                  # (dim, classes)
        self.register_buffer("mu_prec_mu", ((mu @ p) * mu).sum(1))  # (classes,)

    def forward(self, x: torch.Tensor):
        f = self.body(x).flatten(1)
        logits = self.fc(f)
        f = f / (f.norm(dim=1, keepdim=True) + 1e-12)
        quad = ((f @ self.prec) * f).sum(1, keepdim=True)
        m = quad - 2 * (f @ self.prec_mu) + self.mu_prec_mu
        return logits, -m.min(dim=1).values
