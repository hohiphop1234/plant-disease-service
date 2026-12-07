import json

import numpy as np
import pytest
from PIL import Image

from scripts.field_week13 import evaluate_scores, training_table


def test_evaluate_scores_splits_accuracy_by_decision():
    s = {"pv_val": np.array([1.0, 2, 3]), "field_val": np.array([0.5, 1.5]),
         "pv_test": np.array([2.0, 3.0]), "pd_test": np.array([0.0, 2.0, 2.0, 0.5]),
         "synthetic": np.array([-1.0, 1.5]), "cifar10": np.array([-2.0, -3.0])}
    labels = {"pv_test": np.array([0, 1]), "pd_test": np.array([0, 1, 2, -1])}
    preds = {"pv_test": np.array([0, 1]), "pd_test": np.array([0, 1, 0, 0])}
    r = evaluate_scores(s, labels, preds, t=1.0)
    assert r["pd_test_accept"] == 0.5
    assert r["synthetic_reject"] == 0.5 and r["cifar10_reject"] == 1.0
    assert r["pd_test_acc_all"] == pytest.approx(2 / 3)       # unlabelled one ignored
    assert r["pd_test_acc_accepted"] == 0.5                  # accepted: labels 1 (right), 2 (wrong)
    assert r["pd_test_acc_rejected"] == 1.0
    assert r["pd_test_accepted_and_right"] == pytest.approx(1 / 3)


def test_training_table(tmp_path):
    base = tmp_path / "week2.json"
    m = {"accuracy": 0.5, "macro_f1": 0.4, "n": 10}
    base.write_text(json.dumps({"plantvillage_test": m, "plantdoc": m}))
    run = tmp_path / "pv_plus_field"
    run.mkdir()
    (run / "results.json").write_text(json.dumps({"plantvillage_test": m, "plantdoc": m}))
    (run / "history.json").write_text(json.dumps({"best_epoch": 3, "epochs": []}))
    md, data = training_table([str(run)], str(base))
    assert "pv_plus_field | 3 | 0.5000" in md and len(data) == 2


def test_mix_weights_fractions():
    pytest.importorskip("torch")
    from src.data.dataset import mix_weights

    w = np.array(mix_weights([90, 10], [0.7, 0.3]))
    assert w[:90].sum() == pytest.approx(0.7) and w[90:].sum() == pytest.approx(0.3)
    with pytest.raises(ValueError):
        mix_weights([1, 2], [0.5, 0.6])


def test_train_loader_mixes_field_photos(tmp_path):
    pytest.importorskip("torchvision")
    from src.data.dataset import make_train_loader

    for root, cls, n, colour in [("pv/train", "A", 40, (0, 0, 0)), ("pv/train", "B", 40, (0, 0, 0)),
                                 ("field/train", "B", 5, (255, 255, 255))]:
        d = tmp_path / root / cls
        d.mkdir(parents=True)
        for i in range(n):
            Image.new("RGB", (40, 30), colour).save(d / f"{i}.png")
    cfg = {"plantvillage_dir": str(tmp_path / "pv"), "field_dir": str(tmp_path / "field"),
           "field_fraction": 0.5, "image_size": 16, "batch_size": 80, "num_workers": 0,
           "augment": "field"}
    loader, classes = make_train_loader(cfg, seed=0)
    assert classes == ["A", "B"] and len(loader.sampler) == 80
    x, y = next(iter(loader))
    assert x.shape == (80, 3, 16, 16)
    white = (x.mean((1, 2, 3)) > 0).float().mean().item()  # field images are white
    assert 0.3 < white < 0.7
