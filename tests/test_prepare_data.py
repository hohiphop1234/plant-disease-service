from pathlib import Path

import pytest
from PIL import Image

from scripts.prepare_data import map_plantdoc, split_plantvillage


def make_images(folder: Path, n: int) -> None:
    folder.mkdir(parents=True)
    for i in range(n):
        Image.new("RGB", (4, 4)).save(folder / f"{i}.jpg")


def test_split_is_seeded_and_complete(tmp_path):
    make_images(tmp_path / "pv" / "A___healthy", 10)
    counts = split_plantvillage(tmp_path / "pv", tmp_path / "out", (0.8, 0.1, 0.1), 42, copy=True)
    assert counts == {"train": 8, "val": 1, "test": 1}
    counts2 = split_plantvillage(tmp_path / "pv", tmp_path / "out2", (0.8, 0.1, 0.1), 42, copy=True)
    a = sorted(p.name for p in (tmp_path / "out" / "test" / "A___healthy").iterdir())
    b = sorted(p.name for p in (tmp_path / "out2" / "test" / "A___healthy").iterdir())
    assert counts == counts2 and a == b


def test_plantdoc_mapping_merges_and_skips(tmp_path):
    make_images(tmp_path / "pd" / "Apple leaf", 2)
    make_images(tmp_path / "pd" / "Unknown leaf", 3)
    used, skipped = map_plantdoc(
        tmp_path / "pd", tmp_path / "out", {"Apple leaf": "Apple___healthy"},
        {"Apple___healthy"}, copy=True,
    )
    assert used == {"Apple___healthy": 2}
    assert skipped == ["Unknown leaf"]


def test_plantdoc_mapping_rejects_unknown_target(tmp_path):
    make_images(tmp_path / "pd" / "Apple leaf", 1)
    with pytest.raises(ValueError):
        map_plantdoc(tmp_path / "pd", tmp_path / "out", {"Apple leaf": "Nope"}, {"X"}, copy=True)


def test_plantdoc_train_split_drops_test_duplicates(tmp_path):
    from scripts.prepare_data import split_plantdoc_train

    make_images(tmp_path / "pd_train" / "Apple leaf", 0)
    for i in range(10):  # distinct images
        img = Image.new("RGB", (4, 4), (i * 25, 0, 0))
        img.save(tmp_path / "pd_train" / "Apple leaf" / f"{i}.jpg")
    make_images(tmp_path / "pd_test" / "Apple leaf", 0)
    Image.new("RGB", (4, 4), (3, 0, 0)).save(tmp_path / "pd_test" / "Apple leaf" / "t.jpg")
    # same bytes as train image 3 -> must be dropped from training
    (tmp_path / "pd_test" / "Apple leaf" / "t.jpg").write_bytes(
        (tmp_path / "pd_train" / "Apple leaf" / "3.jpg").read_bytes())
    (tmp_path / "pd_train" / "Apple leaf" / "bad.jpg").write_bytes(b"not an image")

    stats = split_plantdoc_train(tmp_path / "pd_train", tmp_path / "pd_test", tmp_path / "out",
                                 {"Apple leaf": "Apple___healthy"}, {"Apple___healthy"},
                                 0.2, 42, copy=True)
    assert stats["dropped_in_test"] == 1 and stats["dropped_unreadable"] == 1
    assert stats["train"] + stats["val"] == 9 and stats["val"] == 2
    files = list((tmp_path / "out").rglob("*.jpg"))
    assert len(files) == 9 and not any(f.name.endswith("__3.jpg") for f in files)
