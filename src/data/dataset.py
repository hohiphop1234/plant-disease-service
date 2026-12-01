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


def make_loader(root: str, split: str | None, cfg: dict, train: bool = False) -> DataLoader:
    path = f"{root}/{split}" if split else root
    ds = datasets.ImageFolder(path, transform=build_transform(cfg["image_size"], train))
    return DataLoader(
        ds,
        batch_size=cfg["batch_size"],
        shuffle=train,
        num_workers=cfg["num_workers"],
    )
