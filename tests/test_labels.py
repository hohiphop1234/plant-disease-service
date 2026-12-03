import json
from pathlib import Path

import yaml


def test_labels_file_has_38_sorted_classes():
    labels = json.loads(Path("configs/labels.json").read_text(encoding="utf-8"))
    assert len(labels) == 38 and labels == sorted(labels)


def test_plantdoc_mapping_targets_are_known_labels():
    labels = set(json.loads(Path("configs/labels.json").read_text(encoding="utf-8")))
    text = Path("configs/plantdoc_to_plantvillage.yaml").read_text(encoding="utf-8")
    mapping = yaml.safe_load(text)
    assert set(mapping.values()) <= labels
