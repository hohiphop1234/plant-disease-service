"""Build the ImageFolder layout the pipeline expects.

- PlantVillage (one folder per class) -> data/plantvillage/{train,val,test}/<class>/
  with a fixed, seeded per-class split.
- PlantDoc (one folder per class, its own names) -> data/plantdoc/<PlantVillage class>/
  using configs/plantdoc_to_plantvillage.yaml. Unmapped PlantDoc classes are skipped.

- PlantDoc train (optional, --pd-train-src) -> data/plantdoc_field/{train,val}/<PV class>/,
  a seeded per-class split for training with field photos. Unreadable files and any image
  whose bytes also appear in PlantDoc test are dropped, so the test score stays clean.

Files are symlinked (copied with --copy) so nothing is duplicated on disk.
"""
import argparse
import hashlib
import random
import shutil
from collections import Counter
from pathlib import Path

import yaml

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def list_images(folder: Path) -> list[Path]:
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in IMG_EXT)


def place(src: Path, dst: Path, copy: bool) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return
    if copy:
        shutil.copy2(src, dst)
    else:
        dst.symlink_to(src.resolve())


def split_plantvillage(src: Path, out: Path, ratios, seed: int, copy: bool) -> Counter:
    rng = random.Random(seed)
    counts: Counter = Counter()
    for cls in sorted(d for d in src.iterdir() if d.is_dir()):
        imgs = list_images(cls)
        rng.shuffle(imgs)
        n_train = int(len(imgs) * ratios[0])
        n_val = int(len(imgs) * ratios[1])
        parts = {
            "train": imgs[:n_train],
            "val": imgs[n_train : n_train + n_val],
            "test": imgs[n_train + n_val :],
        }
        for split, files in parts.items():
            for f in files:
                place(f, out / split / cls.name / f.name, copy)
            counts[split] += len(files)
    return counts


def map_plantdoc(src: Path, out: Path, mapping: dict, pv_classes: set, copy: bool):
    used, skipped = Counter(), []
    for cls in sorted(d for d in src.iterdir() if d.is_dir()):
        target = mapping.get(cls.name)
        if target is None:
            skipped.append(cls.name)
            continue
        if target not in pv_classes:
            raise ValueError(f"Mapping target '{target}' is not a PlantVillage class")
        for f in list_images(cls):
            # prefix with source folder to avoid name clashes when classes merge
            place(f, out / target / f"{cls.name.replace(' ', '_')}__{f.name}", copy)
            used[target] += 1
    return used, skipped


def file_hash(p: Path) -> str:
    return hashlib.md5(p.read_bytes()).hexdigest()


def readable(p: Path) -> bool:
    from PIL import Image

    try:
        with Image.open(p) as img:
            img.verify()
        return True
    except Exception:  # noqa: BLE001 - any decode failure means skip
        return False


def split_plantdoc_train(src: Path, test_src: Path | None, out: Path, mapping: dict,
                         pv_classes: set, val_ratio: float, seed: int, copy: bool) -> dict:
    """Mapped PlantDoc train -> out/{train,val}/<PV class>/, without test duplicates."""
    test_hashes = set()
    if test_src is not None:
        test_hashes = {file_hash(f) for d in test_src.iterdir() if d.is_dir()
                       for f in list_images(d)}
    rng = random.Random(seed)
    by_class: dict[str, list[Path]] = {}
    seen, stats = set(), Counter()
    for cls in sorted(d for d in src.iterdir() if d.is_dir()):
        target = mapping.get(cls.name)
        if target is None:
            stats["skipped_unmapped"] += len(list_images(cls))
            continue
        if target not in pv_classes:
            raise ValueError(f"Mapping target '{target}' is not a PlantVillage class")
        for f in list_images(cls):
            h = file_hash(f)
            if h in test_hashes:
                stats["dropped_in_test"] += 1
            elif h in seen:
                stats["dropped_duplicate"] += 1
            elif not readable(f):
                stats["dropped_unreadable"] += 1
            else:
                seen.add(h)
                by_class.setdefault(target, []).append(f)
    for target, files in sorted(by_class.items()):
        rng.shuffle(files)
        n_val = max(1, round(len(files) * val_ratio)) if len(files) > 1 else 0
        for split, part in (("val", files[:n_val]), ("train", files[n_val:])):
            for f in part:
                name = f"{f.parent.name.replace(' ', '_')}__{f.name}"
                place(f, out / split / target / name, copy)
            stats[split] += len(part)
    return dict(stats)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pv-src", required=True, help="PlantVillage color/ folder (class subfolders)")
    ap.add_argument("--pd-src", required=True, help="PlantDoc split folder, e.g. PlantDoc/test")
    ap.add_argument("--pd-train-src", help="PlantDoc train folder -> data/plantdoc_field")
    ap.add_argument("--pd-val-ratio", type=float, default=0.15)
    ap.add_argument("--out", default="data")
    ap.add_argument("--mapping", default="configs/plantdoc_to_plantvillage.yaml")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--ratios", type=float, nargs=3, default=[0.8, 0.1, 0.1])
    ap.add_argument("--copy", action="store_true", help="Copy instead of symlink")
    a = ap.parse_args()

    out = Path(a.out)
    pv_counts = split_plantvillage(Path(a.pv_src), out / "plantvillage", a.ratios, a.seed, a.copy)
    pv_classes = {d.name for d in (out / "plantvillage" / "train").iterdir() if d.is_dir()}
    print(f"PlantVillage: {len(pv_classes)} classes, {dict(pv_counts)}")

    with open(a.mapping, encoding="utf-8") as f:
        mapping = yaml.safe_load(f)
    used, skipped = map_plantdoc(Path(a.pd_src), out / "plantdoc", mapping, pv_classes, a.copy)
    print(f"PlantDoc: {sum(used.values())} images in {len(used)} PlantVillage classes")
    if skipped:
        print(f"PlantDoc classes skipped (no mapping): {skipped}")
    if a.pd_train_src:
        stats = split_plantdoc_train(Path(a.pd_train_src), Path(a.pd_src), out / "plantdoc_field",
                                     mapping, pv_classes, a.pd_val_ratio, a.seed, a.copy)
        print(f"PlantDoc field train/val: {stats}")


if __name__ == "__main__":
    main()
