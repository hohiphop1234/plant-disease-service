import argparse
import json
from pathlib import Path

import mlflow
import torch
import torch.nn as nn

from src.config import load_config
from src.data.dataset import make_loader
from src.models.classifier import build_model
from src.training.evaluate import evaluate_all, log_results, save_results
from src.training.utils import get_device, set_seed


def main(config_path: str) -> None:
    cfg = load_config(config_path)
    set_seed(cfg["seed"])
    device = get_device(cfg["train"]["device"])
    d, t = cfg["data"], cfg["train"]

    train_loader = make_loader(d["plantvillage_dir"], "train", d, train=True)
    m = cfg["model"]
    model = build_model(m["name"], m["num_classes"], m["pretrained"]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=t["lr"], weight_decay=t["weight_decay"])
    loss_fn = nn.CrossEntropyLoss()

    mlflow.set_tracking_uri(cfg["mlflow"]["tracking_uri"])
    mlflow.set_experiment(cfg["mlflow"]["experiment"])
    out = Path(cfg["output_dir"])
    out.mkdir(parents=True, exist_ok=True)

    with mlflow.start_run():
        mlflow.log_params({"seed": cfg["seed"], **m, **t})
        n = len(train_loader.dataset)
        for epoch in range(t["epochs"]):
            model.train()
            total = 0.0
            for x, y in train_loader:
                x, y = x.to(device), y.to(device)
                opt.zero_grad()
                loss = loss_fn(model(x), y)
                loss.backward()
                opt.step()
                total += loss.item() * len(y)
            mlflow.log_metric("train_loss", total / n, step=epoch)
            print(f"epoch {epoch + 1}/{t['epochs']} loss={total / n:.4f}")

        results = evaluate_all(model, cfg, device)
        log_results(results)
        torch.save(model.state_dict(), out / "model.pt")
        classes = train_loader.dataset.classes
        (out / "labels.json").write_text(json.dumps(classes, ensure_ascii=False), encoding="utf-8")
        table = save_results(results, out)
        mlflow.log_artifacts(str(out))
        mlflow.log_artifact(config_path)
        mlflow.pytorch.log_model(model, "model")
        print(table)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/train.yaml")
    main(ap.parse_args().config)
