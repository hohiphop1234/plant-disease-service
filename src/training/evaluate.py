"""Evaluate a trained model on PlantVillage test and PlantDoc; write a comparison table."""
import argparse
import json
from pathlib import Path

import mlflow
import torch

from src.config import load_config
from src.data.dataset import make_loader
from src.models.classifier import build_model
from src.training.metrics import summarize, to_markdown
from src.training.utils import get_device


@torch.no_grad()
def evaluate(model, loader, device) -> dict:
    model.eval()
    y_true, y_pred = [], []
    for x, y in loader:
        y_pred += model(x.to(device)).argmax(1).cpu().tolist()
        y_true += y.tolist()
    return summarize(y_true, y_pred)


def evaluate_all(model, cfg: dict, device) -> dict:
    d = cfg["data"]
    pv = make_loader(d["plantvillage_dir"], "test", d)
    classes = pv.dataset.classes
    # PlantDoc is aligned to PlantVillage class names; non-overlapping classes are dropped.
    pd_loader = make_loader(d["plantdoc_dir"], None, d, classes=classes)
    return {
        "plantvillage_test": evaluate(model, pv, device),
        "plantdoc": evaluate(model, pd_loader, device),
    }


def save_results(results: dict, out_dir: str | Path) -> str:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    table = to_markdown(results)
    (out / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    (out / "results.md").write_text(table, encoding="utf-8")
    return table


def log_results(results: dict) -> None:
    for ds, metrics in results.items():
        for k, v in metrics.items():
            mlflow.log_metric(f"{ds}_{k}", v)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/train.yaml")
    ap.add_argument("--weights", default="artifacts/model.pt")
    ap.add_argument("--run-id", help="Log metrics to this existing MLflow run")
    args = ap.parse_args()

    cfg = load_config(args.config)
    device = get_device(cfg["train"]["device"])
    model = build_model(cfg["model"]["name"], cfg["model"]["num_classes"], pretrained=False)
    model.load_state_dict(torch.load(args.weights, map_location=device))
    results = evaluate_all(model.to(device), cfg, device)
    print(save_results(results, cfg["output_dir"]))

    if args.run_id:
        mlflow.set_tracking_uri(cfg["mlflow"]["tracking_uri"])
        with mlflow.start_run(run_id=args.run_id):
            log_results(results)
            mlflow.log_artifacts(cfg["output_dir"])
