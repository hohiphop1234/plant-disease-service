import numpy as np

from src.ood.scores import Mahalanobis, energy_score, msp_score


def test_msp_higher_for_peaked_logits():
    peaked = np.array([[10.0, 0.0, 0.0]])
    flat = np.array([[1.0, 1.0, 1.0]])
    assert msp_score(peaked)[0] > msp_score(flat)[0]


def test_energy_higher_for_large_logits():
    assert energy_score(np.array([[10.0, 0.0]]))[0] > energy_score(np.array([[0.1, 0.0]]))[0]


def test_mahalanobis_in_dist_scores_higher():
    rng = np.random.default_rng(0)
    feats = np.vstack([rng.normal(0, 1, (200, 4)), rng.normal(5, 1, (200, 4))])
    labels = np.array([0] * 200 + [1] * 200)
    m = Mahalanobis().fit(feats, labels)
    assert m.score(np.zeros((1, 4)))[0] > m.score(np.full((1, 4), 20.0))[0]
