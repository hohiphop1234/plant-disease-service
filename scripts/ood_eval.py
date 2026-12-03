"""Week 7: OOD detection with MSP, max-logit, energy and Mahalanobis on embeddings.

ID  = PlantVillage (Mahalanobis fitted on train, scores reported on test, val saved for week 8)
OOD = PlantDoc field photos (all images under --ood-dirs; the model never trained on them)

Writes reports/<out>/results.{md,json} and <save-dir>/ood_scores.npz (+ Mahalanobis params).
"""
import argparse
import json
from pathlib import Path

import numpy as np

from src.ood.metrics import summarize
from src.ood.scores import Mahalanobis, energy_score, max_logit_score, msp_score

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def list_images(root: Path) -> list[Path]:
    """All readable images under root (unreadable files are skipped and counted)."""
    from PIL import Image

    good, bad = [], 0
    for p in sorted(p for p in root.rglob("*") if p.suffix.lower() in IMG_EXT):
        try:
            with Image.open(p) as img:
                img.verify()
            good.append(p)
        except Exception:  # noqa: BLE001 - any decode failure means skip
            bad += 1
    if bad:
        print(f"{root}: skipped {bad} unreadable images")
    return good


def set_name(d: str) -> str:
    """'/tmp/plantdoc/test' -> 'plantdoc_test'."""
    p = Path(d)
    return f"{p.parent.name}_{p.name}"


def extract(model, paths, transform, device, batch: int, workers: int):
    """Return (logits, penultimate features) for a list of image paths."""
    import torch
    from PIL import Image
    from torch.utils.data import DataLoader, Dataset

    class Paths(Dataset):
        def __len__(self):
            return len(paths)

        def __getitem__(self, i):
            with Image.open(paths[i]) as img:
                return transform(img.convert("RGB"))

    feats = []
    hook = model.avgpool.register_forward_hook(lambda m, i, o: feats.append(o.flatten(1).cpu()))
    logits = []
    loader = DataLoader(Paths(), batch_size=batch, num_workers=workers)
    with torch.inference_mode():
        for x in loader:
            logits.append(model(x.to(device)).float().cpu())
    hook.remove()
    return torch.cat(logits).numpy(), torch.cat(feats).float().numpy()


def to_markdown(results: dict, ood_sets: list[str]) -> str:
    head = "| Method |" + "".join(f" AUROC ({s}) | FPR@95TPR ({s}) |" for s in ood_sets)
    sep = "|---|" + "---|---|" * len(ood_sets)
    rows = [head, sep]
    for method, per in results.items():
        cells = "".join(
            f" {per[s]['auroc']:.4f} | {per[s]['fpr_at_95_tpr']:.4f} |" for s in ood_sets
        )
        rows.append(f"| {method} |{cells}")
    return "\n".join(rows)


def main(a) -> None:
    import torch

    from scripts.compare_runtimes import list_samples
    from src.config import load_config
    from src.data.dataset import build_transform
    from src.models.classifier import build_model

    cfg = load_config(a.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(cfg["model"]["name"], cfg["model"]["num_classes"], pretrained=False)
    model.load_state_dict(torch.load(a.weights, map_location="cpu"))
    model.eval().to(device)
    tf = build_transform(cfg["data"]["image_size"], train=False)

    data = Path(a.data)
    classes = sorted(d.name for d in (data / "plantvillage" / "train").iterdir() if d.is_dir())
    pv = data / "plantvillage"
    id_sets = {s: list_samples(pv / s, classes) for s in ("train", "val", "test")}
    ood_paths = {set_name(d): list_images(Path(d)) for d in a.ood_dirs}
    for name, paths in ood_paths.items():
        print(f"OOD set {name}: {len(paths)} images")

    out = {}
    for split, samples in id_sets.items():
        logits, feats = extract(model, [p for p, _ in samples], tf, device, a.batch, a.workers)
        out[f"pv_{split}"] = {"logits": logits, "feats": feats,
                              "labels": np.array([lbl for _, lbl in samples])}
        print(f"pv_{split}: {len(samples)} images, acc "
              f"{np.mean(logits.argmax(1) == out[f'pv_{split}']['labels']):.4f}")
    for name, paths in ood_paths.items():
        logits, feats = extract(model, paths, tf, device, a.batch, a.workers)
        out[f"ood_{name}"] = {"logits": logits, "feats": feats}

    train = out["pv_train"]
    maha = Mahalanobis().fit(train["feats"], train["labels"])
    maha_l2 = Mahalanobis(normalize=True).fit(train["feats"], train["labels"])
    methods = {
        "MSP": lambda d: msp_score(d["logits"]),
        "Max logit": lambda d: max_logit_score(d["logits"]),
        "Energy": lambda d: energy_score(d["logits"]),
        "Mahalanobis": lambda d: maha.score(d["feats"]),
        "Mahalanobis (L2-norm features)": lambda d: maha_l2.score(d["feats"]),
    }

    scores = {m: {k: fn(v) for k, v in out.items() if k != "pv_train"} for m, fn in methods.items()}
    ood_names = [f"ood_{n}" for n in ood_paths]
    if len(ood_names) > 1:  # also report all OOD images pooled together
        for m in scores:
            scores[m]["ood_plantdoc_all"] = np.concatenate([scores[m][n] for n in ood_names])
        ood_names.append("ood_plantdoc_all")

    results = {
        m: {n.removeprefix("ood_"): summarize(s["pv_test"], s[n]) for n in ood_names}
        for m, s in scores.items()
    }

    rep = Path(a.out)
    rep.mkdir(parents=True, exist_ok=True)
    ood_labels = [n.removeprefix("ood_") for n in ood_names]
    meta = {"id_test": len(id_sets["test"]), "maha_fit": len(id_sets["train"]),
            **{f"ood_{k}": len(v) for k, v in ood_paths.items()}}
    (rep / "results.json").write_text(json.dumps({"meta": meta, "results": results}, indent=2))
    table = to_markdown(results, ood_labels)
    (rep / "results.md").write_text(
        "ID = PlantVillage test, OOD = PlantDoc. Higher AUROC / lower FPR@95TPR is better.\n\n"
        + table + "\n", encoding="utf-8")
    print(table)

    save = Path(a.save_dir)
    save.mkdir(parents=True, exist_ok=True)
    flat = {f"{m}|{k}": v for m, s in scores.items() for k, v in s.items()}
    flat.update({f"labels|{k}": v["labels"] for k, v in out.items() if "labels" in v})
    flat.update({f"pred|{k}": v["logits"].argmax(1) for k, v in out.items()})
    np.savez_compressed(save / "ood_scores.npz", **flat)
    np.savez_compressed(save / "mahalanobis.npz", **maha.state())
    np.savez_compressed(save / "mahalanobis_l2.npz", **maha_l2.state())
    print(f"Saved scores and Mahalanobis params to {save}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/train.yaml")
    ap.add_argument("--weights", default="artifacts/model.pt")
    ap.add_argument("--data", default="data")
    ap.add_argument("--ood-dirs", nargs="+", required=True)
    ap.add_argument("--out", default="reports/week7")
    ap.add_argument("--save-dir", default="artifacts/ood")
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--workers", type=int, default=4)
    main(ap.parse_args())
