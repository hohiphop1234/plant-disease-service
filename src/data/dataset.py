from torch.utils.data import DataLoader
from torchvision import datasets, transforms

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


def build_transform(image_size: int, train: bool = False):
    ops = [transforms.Resize((image_size, image_size))]
    if train:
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
    ds = datasets.ImageFolder(path, transform=build_transform(cfg["image_size"], train))
    if classes is not None:
        ds = align_to_classes(ds, classes)
    return DataLoader(
        ds,
        batch_size=cfg["batch_size"],
        shuffle=train,
        num_workers=cfg["num_workers"],
    )
