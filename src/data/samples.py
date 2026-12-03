"""Dependency-free helpers for listing ImageFolder-style samples."""
from pathlib import Path

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def list_samples(root: Path, classes: list[str]) -> list[tuple[Path, int]]:
    """(path, label) for every image under root/<class>/, labels indexed by `classes`."""
    idx = {c: i for i, c in enumerate(classes)}
    out = []
    for cls in sorted(d for d in Path(root).iterdir() if d.is_dir() and d.name in idx):
        out += [(p, idx[cls.name]) for p in sorted(cls.iterdir()) if p.suffix.lower() in IMG_EXT]
    return out
