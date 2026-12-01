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
