import argparse

import torch
from sklearn.metrics import accuracy_score, f1_score

from src.config import load_config
from src.data.dataset import make_loader
from src.models.classifier import build_model
from src.training.utils import get_device


@torch.no_grad()
def evaluate(model, loader, device) -> dict:
    model.eval()
    y_true, y_pred = [], []
    for x, y in loader:
        y_pred += model(x.to(device)).argmax(1).cpu().tolist()
        y_true += y.tolist()
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro"),
    }


def evaluate_all(model, cfg: dict, device) -> dict:
    d = cfg["data"]
    return {
        "plantvillage_test": evaluate(model, make_loader(d["plantvillage_dir"], "test", d), device),
        "plantdoc": evaluate(model, make_loader(d["plantdoc_dir"], None, d), device),
    }


def to_markdown(results: dict) -> str:
    rows = ["| Dataset | Accuracy | Macro-F1 |", "|---|---|---|"]
    for name, m in results.items():
        rows.append(f"| {name} | {m['accuracy']:.4f} | {m['macro_f1']:.4f} |")
    return "\n".join(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/train.yaml")
    ap.add_argument("--weights", required=True)
    args = ap.parse_args()
    cfg = load_config(args.config)
    device = get_device(cfg["train"]["device"])
    model = build_model(cfg["model"]["name"], cfg["model"]["num_classes"], pretrained=False)
    model.load_state_dict(torch.load(args.weights, map_location=device))
    print(to_markdown(evaluate_all(model.to(device), cfg, device)))
