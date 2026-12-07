import argparse
import copy
import json
from pathlib import Path

import mlflow
import torch
import torch.nn as nn

from src.config import load_config
from src.data.dataset import has_split, make_loader, make_train_loader
from src.models.classifier import build_model
from src.training.evaluate import evaluate, evaluate_all, log_results, save_results
from src.training.utils import get_device, set_seed


def build_scheduler(opt, t: dict):
    name = t.get("scheduler", "none")
    if name == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=t["epochs"])
    if name == "none":
        return None
    raise ValueError(f"Unknown scheduler: {name}")


def main(config_path: str) -> None:
    cfg = load_config(config_path)
    set_seed(cfg["seed"])
    device = get_device(cfg["train"]["device"])
    d, t = cfg["data"], cfg["train"]

    train_loader, classes = make_train_loader(d, seed=cfg["seed"])
    val_loaders = {"val": make_loader(d["plantvillage_dir"], "val", d)}
    if has_split(d.get("field_dir"), "val"):
        val_loaders["field_val"] = make_loader(d["field_dir"], "val", d, classes=classes)
    # "pv_val": PlantVillage val accuracy; "mean_val": mean accuracy over all val sets.
    select_on = t.get("select_on", "pv_val")
    m = cfg["model"]
    model = build_model(m["name"], m["num_classes"], m["pretrained"]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=t["lr"], weight_decay=t["weight_decay"])
    scheduler = build_scheduler(opt, t)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=t.get("label_smoothing", 0.0))

    mlflow.set_tracking_uri(cfg["mlflow"]["tracking_uri"])
    mlflow.set_experiment(cfg["mlflow"]["experiment"])
    out = Path(cfg["output_dir"])
    out.mkdir(parents=True, exist_ok=True)

    with mlflow.start_run():
        mlflow.log_params({"seed": cfg["seed"], **m, **t, "augment": d.get("augment", "basic"),
                           "field_dir": d.get("field_dir"),
                           "field_fraction": d.get("field_fraction")})
        n = len(train_loader.sampler)
        best_acc, best_epoch, best_state = -1.0, -1, None
        history = []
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
            if scheduler is not None:
                scheduler.step()

            row = {"epoch": epoch + 1, "train_loss": total / n, "lr": opt.param_groups[0]["lr"]}
            for name, loader in val_loaders.items():
                v = evaluate(model, loader, device)
                row[f"{name}_accuracy"], row[f"{name}_macro_f1"] = v["accuracy"], v["macro_f1"]
            history.append(row)
            mlflow.log_metrics({k: v for k, v in row.items() if k != "epoch"}, step=epoch)
            print(" ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}"
                           for k, v in row.items()))
            if select_on == "pv_val":
                score = row["val_accuracy"]
            elif select_on == "mean_val":
                score = sum(row[f"{k}_accuracy"] for k in val_loaders) / len(val_loaders)
            else:
                raise ValueError(f"Unknown select_on: {select_on}")
            if score > best_acc:
                best_acc, best_epoch = score, epoch + 1
                best_state = copy.deepcopy({k: v.cpu() for k, v in model.state_dict().items()})

        # Report the checkpoint that did best on the PlantVillage validation split.
        model.load_state_dict(best_state)
        mlflow.log_metrics({"best_val_score": best_acc, "best_epoch": best_epoch})
        print(f"best epoch {best_epoch} ({select_on})={best_acc:.4f}")
        (out / "history.json").write_text(json.dumps(
            {"select_on": select_on, "best_epoch": best_epoch, "epochs": history}, indent=2))

        results = evaluate_all(model, cfg, device)
        log_results(results)
        torch.save(model.state_dict(), out / "model.pt")
        (out / "labels.json").write_text(json.dumps(classes, ensure_ascii=False), encoding="utf-8")
        table = save_results(results, out)
        mlflow.log_artifacts(str(out))
        mlflow.log_artifact(config_path)
        print(table)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/train.yaml")
    main(ap.parse_args().config)
