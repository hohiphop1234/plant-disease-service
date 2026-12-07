from pathlib import Path

import torch
from torch.utils.data import ConcatDataset, DataLoader, WeightedRandomSampler
from torchvision import datasets, transforms

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


def build_transform(image_size: int, train: bool = False, augment: str = "basic"):
    """Eval: resize only. Train "basic": + horizontal flip (weeks 2-12).
    Train "field": random crops, flips, rotation, colour/lighting jitter and blur, to make
    lab photos look less uniform (framing, light, focus) like photos taken in the field."""
    if train and augment == "field":
        ops = [
            transforms.RandomResizedCrop(image_size, scale=(0.35, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.RandomRotation(20),
            transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4, hue=0.05),
            transforms.RandomApply([transforms.GaussianBlur(5, sigma=(0.1, 2.0))], p=0.2),
        ]
    else:
        ops = [transforms.Resize((image_size, image_size))]
        if train:
            if augment != "basic":
                raise ValueError(f"Unknown augment: {augment}")
            ops.append(transforms.RandomHorizontalFlip())
    ops += [transforms.ToTensor(), transforms.Normalize(MEAN, STD)]
    return transforms.Compose(ops)


def align_to_classes(ds: datasets.ImageFolder, classes: list[str]) -> datasets.ImageFolder:
    """Re-index ``ds`` to ``classes`` (by name) and drop images of classes not in it.

    PlantDoc covers fewer classes than PlantVillage, so ImageFolder's own indices
    would not line up with the model's output. Matching by name fixes that.
    """
    idx = {c: i for i, c in enumerate(classes)}
    names = ds.classes
    ds.samples = [(p, idx[names[t]]) for p, t in ds.samples if names[t] in idx]
    ds.imgs = ds.samples
    ds.targets = [t for _, t in ds.samples]
    ds.classes = list(classes)
    ds.class_to_idx = idx
    return ds


def make_loader(
    root: str,
    split: str | None,
    cfg: dict,
    train: bool = False,
    classes: list[str] | None = None,
) -> DataLoader:
    path = f"{root}/{split}" if split else root
    tf = build_transform(cfg["image_size"], train, cfg.get("augment", "basic"))
    ds = datasets.ImageFolder(path, transform=tf)
    if classes is not None:
        ds = align_to_classes(ds, classes)
    return DataLoader(
        ds,
        batch_size=cfg["batch_size"],
        shuffle=train,
        num_workers=cfg["num_workers"],
    )


def mix_weights(sizes: list[int], fractions: list[float]) -> list[float]:
    """Per-sample weights so that dataset i makes up ``fractions[i]`` of the draws."""
    if len(sizes) != len(fractions) or abs(sum(fractions) - 1) > 1e-6:
        raise ValueError("one fraction per dataset, summing to 1")
    out: list[float] = []
    for n, f in zip(sizes, fractions, strict=True):
        out += [f / n] * n
    return out


def make_train_loader(cfg: dict, seed: int = 0) -> tuple[DataLoader, list[str]]:
    """PlantVillage train, optionally mixed with labelled field photos (``field_dir``).

    The small field set is oversampled so it is ``field_fraction`` of every epoch; an epoch
    has as many draws as PlantVillage train has images, so epochs stay comparable."""
    tf = build_transform(cfg["image_size"], True, cfg.get("augment", "basic"))
    pv = datasets.ImageFolder(f"{cfg['plantvillage_dir']}/train", transform=tf)
    classes = list(pv.classes)
    field_dir = cfg.get("field_dir")
    if not field_dir:
        loader = DataLoader(pv, batch_size=cfg["batch_size"], shuffle=True,
                            num_workers=cfg["num_workers"])
        return loader, classes

    field = align_to_classes(datasets.ImageFolder(f"{field_dir}/train", transform=tf), classes)
    frac = cfg.get("field_fraction", 0.3)
    weights = mix_weights([len(pv), len(field)], [1 - frac, frac])
    sampler = WeightedRandomSampler(weights, num_samples=len(pv), replacement=True,
                                    generator=torch.Generator().manual_seed(seed))
    loader = DataLoader(ConcatDataset([pv, field]), batch_size=cfg["batch_size"],
                        sampler=sampler, num_workers=cfg["num_workers"])
    return loader, classes


def has_split(root: str | None, split: str) -> bool:
    return bool(root) and (Path(root) / split).is_dir()
