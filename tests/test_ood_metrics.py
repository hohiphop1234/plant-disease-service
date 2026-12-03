import numpy as np
import pytest

from src.ood.metrics import auroc, fpr_at_tpr, threshold_at_tpr
from src.ood.scores import Mahalanobis, max_logit_score


def test_auroc_perfect_and_random():
    assert auroc([2, 3, 4], [0, 1]) == 1.0
    assert auroc([0, 1], [2, 3]) == 0.0
    assert auroc([1, 1, 1], [1, 1]) == 0.5


def test_auroc_matches_sklearn():
    sk = pytest.importorskip("sklearn.metrics")
    rng = np.random.default_rng(0)
    id_s, ood_s = rng.normal(1, 1, 300), rng.normal(0, 1, 200).round(1)
    y = np.r_[np.ones(300), np.zeros(200)]
    assert auroc(id_s, ood_s) == pytest.approx(sk.roc_auc_score(y, np.r_[id_s, ood_s]))


def test_fpr_at_95_tpr():
    id_s = np.arange(100)  # threshold keeps 95 of 100 -> t = 5
    assert threshold_at_tpr(id_s, 0.95) == 5
    assert fpr_at_tpr(id_s, [4, 5, 6, 100], 0.95) == 0.75
    assert np.mean(id_s >= threshold_at_tpr(id_s, 0.95)) >= 0.95


def test_mahalanobis_batched_equals_unbatched():
    rng = np.random.default_rng(1)
    feats = rng.normal(size=(300, 6))
    labels = rng.integers(0, 3, 300)
    m = Mahalanobis().fit(feats, labels)
    x = rng.normal(size=(50, 6))
    np.testing.assert_allclose(m.score(x, batch=7), m.score(x, batch=1000))


def test_mahalanobis_normalized_is_scale_invariant():
    rng = np.random.default_rng(2)
    feats = rng.normal(size=(200, 5)) + 3
    labels = rng.integers(0, 2, 200)
    m = Mahalanobis(normalize=True).fit(feats, labels)
    x = rng.normal(size=(10, 5)) + 3
    np.testing.assert_allclose(m.score(x), m.score(10 * x))


def test_max_logit():
    assert max_logit_score(np.array([[1.0, 5.0, 2.0]]))[0] == 5.0


def test_ood_eval_helpers(tmp_path):
    from PIL import Image

    from scripts.ood_eval import list_images, set_name, to_markdown

    (tmp_path / "a").mkdir()
    Image.new("RGB", (4, 4)).save(tmp_path / "a" / "ok.jpg")
    (tmp_path / "a" / "broken.jpg").write_bytes(b"not a jpeg")
    assert [p.name for p in list_images(tmp_path)] == ["ok.jpg"]
    assert set_name("/tmp/plantdoc/test") == "plantdoc_test"
    r = {"auroc": 0.9, "fpr_at_95_tpr": 0.3, "n_id": 1, "n_ood": 1}
    assert "Energy" in to_markdown({"Energy": {"pd": r}}, ["pd"])
