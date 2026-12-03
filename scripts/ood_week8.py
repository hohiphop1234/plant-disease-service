"""Week 8: build the deployed OOD model, pick thresholds on PlantVillage val, evaluate.

1. Fit Mahalanobis (L2-normalised features) on PlantVillage train.
2. Export classifier + OOD head to ONNX (outputs: logits, ood_score), check parity,
   quantize the conv layers to INT8 (the Mahalanobis head stays FP32).
3. With the *deployed INT8 model*, choose each method's threshold so that `--tpr` of
   PlantVillage **val** images are accepted, then report on held-out sets:
   PlantVillage test (ID), PlantDoc field photos, synthetic images, CIFAR-10 (non-plant).
4. Write artifacts/ood_threshold.json for the API and reports/week8/results.{md,json}.
"""
import argparse
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import yaml
from PIL import Image, ImageDraw

from src.data.samples import list_samples
from src.ood.metrics import auroc, threshold_at_tpr
from src.ood.scores import Mahalanobis, energy_score, msp_score


def make_synthetic(out_dir: Path, n: int, seed: int = 0, size: int = 256) -> list[Path]:
    """Non-leaf images: noise, flat colour, gradients, green ellipses, random shapes."""
    rng = np.random.default_rng(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for i in range(n):
        kind = i % 5
        if kind == 0:
            img = Image.fromarray(rng.integers(0, 256, (size, size, 3), dtype=np.uint8))
        elif kind == 1:
            img = Image.new("RGB", (size, size), tuple(int(c) for c in rng.integers(0, 256, 3)))
        elif kind == 2:
            a, b = rng.integers(0, 256, 3), rng.integers(0, 256, 3)
            t = np.linspace(0, 1, size)[:, None, None]
            arr = (a * (1 - t) + b * t).astype(np.uint8).repeat(size, axis=1)
            img = Image.fromarray(arr)
        elif kind == 3:  # the README example: green ellipse on a light background
            img = Image.new("RGB", (size, size), (230, 230, 230))
            w, h = rng.integers(80, 220), rng.integers(60, 160)
            x0, y0 = rng.integers(0, size - w), rng.integers(0, size - h)
            g = (int(rng.integers(30, 90)), int(rng.integers(110, 190)), int(rng.integers(30, 80)))
            ImageDraw.Draw(img).ellipse([x0, y0, x0 + w, y0 + h], fill=g)
        else:
            img = Image.new("RGB", (size, size), (255, 255, 255))
            d = ImageDraw.Draw(img)
            for _ in range(int(rng.integers(3, 8))):
                x0, y0 = rng.integers(0, size - 40, 2)
                x1, y1 = x0 + rng.integers(20, 120), y0 + rng.integers(20, 120)
                colour = tuple(int(c) for c in rng.integers(0, 256, 3))
                (d.rectangle if rng.random() < 0.5 else d.ellipse)([x0, y0, x1, y1], fill=colour)
        p = out_dir / f"synthetic_{i:04d}.png"
        img.save(p)
        paths.append(p)
    return paths


def export_cifar10(out_dir: Path, n: int, seed: int = 0) -> list[Path]:
    from torchvision.datasets import CIFAR10

    ds = CIFAR10(root=str(out_dir.parent / "cifar_raw"), train=False, download=True)
    idx = random.Random(seed).sample(range(len(ds)), n)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for i in idx:
        p = out_dir / f"cifar_{i:05d}.png"
        ds[i][0].save(p)
        paths.append(p)
    return paths


def plantdoc_samples(dirs: list[str], mapping: dict, classes: list[str]):
    """(path, PlantVillage label or -1) for every readable PlantDoc image."""
    from scripts.ood_eval import list_images

    idx = {c: i for i, c in enumerate(classes)}
    out = []
    for d in dirs:
        for p in list_images(Path(d)):
            out.append((p, idx.get(mapping.get(p.parent.name, ""), -1)))
    return out


def run_onnx(model_path: str, paths: list[Path], size: int, batch: int, threads: int):
    import onnxruntime as ort

    from src.serving.predictor import preprocess

    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    sess = ort.InferenceSession(model_path, so, providers=["CPUExecutionProvider"])
    name = sess.get_inputs()[0].name
    logits, ood = [], []
    for i in range(0, len(paths), batch):
        arrs = []
        for p in paths[i : i + batch]:
            with Image.open(p) as img:
                arrs.append(preprocess(img, size))
        lg, sc = sess.run(None, {name: np.concatenate(arrs)})
        logits.append(lg)
        ood.append(sc)
    return np.concatenate(logits), np.concatenate(ood)


def sha16(path: str) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]


def main(a) -> None:
    import torch

    from scripts.ood_eval import extract
    from scripts.quantize_onnx import quantize
    from src.config import load_config
    from src.data.dataset import build_transform
    from src.models.classifier import build_model
    from src.models.ood_head import ClassifierWithOOD

    cfg = load_config(a.config)
    size = cfg["data"]["image_size"]
    data = Path(a.data)
    pv = data / "plantvillage"
    classes = sorted(d.name for d in (pv / "train").iterdir() if d.is_dir())
    art = Path(a.artifacts)
    art.mkdir(parents=True, exist_ok=True)

    # 1. Mahalanobis statistics from PlantVillage train features (GPU if available).
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(cfg["model"]["name"], cfg["model"]["num_classes"], pretrained=False)
    model.load_state_dict(torch.load(a.weights, map_location="cpu"))
    model.eval().to(device)
    train = list_samples(pv / "train", classes)
    tf = build_transform(size, train=False)
    _, feats = extract(model, [p for p, _ in train], tf, device, a.batch, a.workers)
    maha = Mahalanobis(normalize=True).fit(feats, np.array([lbl for _, lbl in train]))
    print(f"Mahalanobis fitted on {len(train)} PlantVillage train images")

    # 2. Export classifier + OOD head, check parity, quantize conv layers.
    head = ClassifierWithOOD(model.cpu(), maha.means, maha.prec).eval()
    fp32, int8 = str(art / "model_ood.onnx"), str(art / "model_ood.int8.onnx")
    x = torch.randn(1, 3, size, size)
    kwargs = dict(input_names=["input"], output_names=["logits", "ood_score"],
                  dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"},
                                "ood_score": {0: "batch"}}, opset_version=17)
    try:
        torch.onnx.export(head, x, fp32, dynamo=False, **kwargs)
    except TypeError:
        torch.onnx.export(head, x, fp32, **kwargs)

    val = list_samples(pv / "val", classes)
    probe = [p for p, _ in val[:: max(1, len(val) // 64)]][:64]
    lg_o, sc_o = run_onnx(fp32, probe, size, a.batch, a.threads)
    lg_t, ft_t = extract(model.to(device), probe, tf, device, a.batch, 0)
    parity = {
        "logits_max_abs_diff": float(np.abs(lg_o - lg_t).max()),
        "ood_score_max_rel_diff": float(
            np.max(np.abs(sc_o - maha.score(ft_t)) / (np.abs(maha.score(ft_t)) + 1e-6))),
    }
    print("ONNX parity:", parity)

    quantize(fp32, int8, str(pv / "val"), per_class=8, size=size, op_types=["Conv"])

    # 3. Evaluation sets.
    with open(a.mapping, encoding="utf-8") as f:
        mapping = yaml.safe_load(f)
    tmp = Path(a.tmp)
    sets = {
        "pv_val": val,
        "pv_test": list_samples(pv / "test", classes),
        "plantdoc": plantdoc_samples(a.pd_dirs, mapping, classes),
        "synthetic": [(p, -1) for p in make_synthetic(tmp / "synthetic", a.synthetic_n)],
        "cifar10": [(p, -1) for p in export_cifar10(tmp / "cifar_png", a.cifar_n)],
    }
    outs = {}
    for name, samples in sets.items():
        lg, sc = run_onnx(int8, [p for p, _ in samples], size, a.batch, a.threads)
        outs[name] = {"logits": lg, "maha": sc, "labels": np.array([lbl for _, lbl in samples])}
        print(f"{name}: {len(samples)} images")

    methods = {
        "MSP": lambda o: msp_score(o["logits"]),
        "Energy": lambda o: energy_score(o["logits"]),
        "Mahalanobis-L2": lambda o: o["maha"],
    }
    ood_sets = ["plantdoc", "synthetic", "cifar10"]
    results = {}
    for m, fn in methods.items():
        s = {k: fn(v) for k, v in outs.items()}
        t = threshold_at_tpr(s["pv_val"], a.tpr)
        r = {"threshold": t,
             "val_accept": float(np.mean(s["pv_val"] >= t)),
             "test_accept": float(np.mean(s["pv_test"] >= t))}
        for o in ood_sets:
            r[f"{o}_reject"] = float(np.mean(s[o] < t))
            r[f"{o}_auroc"] = auroc(s["pv_test"], s[o])
        # Accuracy split by the OOD decision (labelled images only).
        for k in ("pv_test", "plantdoc"):
            lab = outs[k]["labels"]
            ok = lab >= 0
            pred = outs[k]["logits"].argmax(1)
            acc = s[k] >= t
            r[f"{k}_acc_all"] = float(np.mean(pred[ok] == lab[ok]))
            r[f"{k}_acc_accepted"] = float(np.mean(pred[ok & acc] == lab[ok & acc])) \
                if (ok & acc).any() else None
            r[f"{k}_acc_rejected"] = float(np.mean(pred[ok & ~acc] == lab[ok & ~acc])) \
                if (ok & ~acc).any() else None
            r[f"{k}_n_labelled"] = int(ok.sum())
        results[m] = r

    chosen = "Mahalanobis-L2"
    thr = {"method": "mahalanobis_l2", "threshold": results[chosen]["threshold"],
           "tpr_target": a.tpr, "val_accept": results[chosen]["val_accept"],
           "model_file": Path(int8).name, "model_sha256": sha16(int8)}
    (art / "ood_threshold.json").write_text(json.dumps(thr, indent=2))

    rep = Path(a.out)
    rep.mkdir(parents=True, exist_ok=True)
    meta = {"tpr_target": a.tpr, "parity_fp32": parity,
            "sizes": {k: len(v) for k, v in sets.items()},
            "model_mb": {"fp32": Path(fp32).stat().st_size / 1e6,
                         "int8": Path(int8).stat().st_size / 1e6}}
    (rep / "results.json").write_text(json.dumps(
        {"meta": meta, "results": results, "deployed": thr}, indent=2))

    def pct(v):
        return "n/a" if v is None else f"{100 * v:.1f}%"

    lines = [
        f"Deployed INT8 model, thresholds chosen on PlantVillage val (target TPR {a.tpr:.0%}).",
        "",
        "| Method | PV test accepted | PlantDoc rejected | Synthetic rejected | CIFAR-10 rejected |"
        " AUROC PD | AUROC synth | AUROC CIFAR |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for m, r in results.items():
        lines.append(
            f"| {m} | {pct(r['test_accept'])} | {pct(r['plantdoc_reject'])} | "
            f"{pct(r['synthetic_reject'])} | {pct(r['cifar10_reject'])} | "
            f"{r['plantdoc_auroc']:.4f} | {r['synthetic_auroc']:.4f} | {r['cifar10_auroc']:.4f} |")
    lines += ["", "Classifier accuracy split by the OOD decision:", "",
              "| Method | PV test acc (accepted) | PlantDoc acc (all) | PlantDoc acc (accepted) |"
              " PlantDoc acc (rejected) |",
              "|---|---|---|---|---|"]
    for m, r in results.items():
        lines.append(f"| {m} | {pct(r['pv_test_acc_accepted'])} | {pct(r['plantdoc_acc_all'])} | "
                     f"{pct(r['plantdoc_acc_accepted'])} | {pct(r['plantdoc_acc_rejected'])} |")
    table = "\n".join(lines)
    (rep / "results.md").write_text(table + "\n", encoding="utf-8")
    print(table)
    print("Deployed threshold:", thr)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/train.yaml")
    ap.add_argument("--weights", default="artifacts/model.pt")
    ap.add_argument("--data", default="data")
    ap.add_argument("--pd-dirs", nargs="+", required=True)
    ap.add_argument("--mapping", default="configs/plantdoc_to_plantvillage.yaml")
    ap.add_argument("--artifacts", default="artifacts")
    ap.add_argument("--out", default="reports/week8")
    ap.add_argument("--tmp", default="/tmp/ood_sets")
    ap.add_argument("--tpr", type=float, default=0.95)
    ap.add_argument("--synthetic-n", type=int, default=500)
    ap.add_argument("--cifar-n", type=int, default=2000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--threads", type=int, default=4)
    main(ap.parse_args())
