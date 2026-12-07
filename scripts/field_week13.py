"""Week 13: train with field photos, then rebuild the deployed OOD model and compare.

Inputs: the weights of a model trained with PlantDoc train in the mix (configs/train_field.yaml),
the run folders of the training runs (results.json + history.json), and optionally the
week-8 deployed model + threshold for a same-images comparison.

1. Fit Mahalanobis (L2-normalised features) on PlantVillage train + PlantDoc field train,
   export classifier + OOD head to ONNX, quantize the convs to INT8 (calibration on both vals).
2. Thresholds on the deployed INT8 model: the lower of the two 95%-acceptance thresholds on
   PlantVillage val and PlantDoc field val, so both kinds of photo keep >= 95% acceptance.
3. Held-out evaluation: PlantVillage test, PlantDoc test (236 photos never used for training or
   thresholds), synthetic images and CIFAR-10. Same sets for the week-8 model if given.
4. artifacts/ood_threshold.json + reports/week13/results.{md,json}.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from scripts.ood_week8 import export_cifar10, make_synthetic, run_onnx, sha16
from src.data.samples import list_samples
from src.ood.metrics import auroc, threshold_at_tpr
from src.ood.scores import Mahalanobis, energy_score, msp_score

ID_SETS = ["pv_test", "pd_test"]
OOD_SETS = ["synthetic", "cifar10"]


def pct(v) -> str:
    return "n/a" if v is None else f"{100 * v:.1f}%"


def evaluate_scores(s: dict, labels: dict, preds: dict, t: float) -> dict:
    """Acceptance/rejection rates and accuracy split by the OOD decision for one threshold."""
    r = {"threshold": float(t)}
    for k in ("pv_val", "field_val", *ID_SETS):
        if k in s:
            r[f"{k}_accept"] = float(np.mean(s[k] >= t))
    for o in (o for o in OOD_SETS if o in s):
        r[f"{o}_reject"] = float(np.mean(s[o] < t))
        r[f"{o}_auroc"] = auroc(np.concatenate([s[k] for k in ID_SETS]), s[o])
    for k in ID_SETS:
        ok, acc = labels[k] >= 0, s[k] >= t
        right = preds[k] == labels[k]
        r[f"{k}_acc_all"] = float(np.mean(right[ok]))
        r[f"{k}_acc_accepted"] = float(np.mean(right[ok & acc])) if (ok & acc).any() else None
        r[f"{k}_acc_rejected"] = float(np.mean(right[ok & ~acc])) if (ok & ~acc).any() else None
        # Share of all labelled images that are accepted AND right: what a user actually gets.
        r[f"{k}_accepted_and_right"] = float(np.mean(acc[ok] & right[ok]))
    return r


def run_sets(model_path: str, sets: dict, size: int, batch: int, threads: int):
    outs = {}
    for name, samples in sets.items():
        lg, sc = run_onnx(model_path, [p for p, _ in samples], size, batch, threads)
        outs[name] = {"logits": lg, "maha": sc, "labels": np.array([lbl for _, lbl in samples])}
    return outs


def training_table(runs: list[str], baseline: str | None) -> tuple[str, dict]:
    rows = ["| Model | Best epoch | PV test acc | PlantDoc test acc | PlantDoc test macro-F1 |",
            "|---|---|---|---|---|"]
    data = {}
    if baseline and Path(baseline).exists():
        b = json.loads(Path(baseline).read_text())
        data["baseline (week 2)"] = b
        pv_b, pd_b = b["plantvillage_test"], b["plantdoc"]
        rows.append(f"| baseline (week 2: PV only, flip) | 6 | {pv_b['accuracy']:.4f}"
                    f" | {pd_b['accuracy']:.4f} | {pd_b['macro_f1']:.4f} |")
    for run in runs:
        rd = Path(run)
        res = json.loads((rd / "results.json").read_text())
        hist = json.loads((rd / "history.json").read_text())
        data[rd.name] = {**res, "history": hist}
        pv_r, pd_r = res["plantvillage_test"], res["plantdoc"]
        rows.append(f"| {rd.name} | {hist['best_epoch']} | {pv_r['accuracy']:.4f}"
                    f" | {pd_r['accuracy']:.4f} | {pd_r['macro_f1']:.4f} |")
    return "\n".join(rows), data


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
    pv, field = Path(a.data) / "plantvillage", Path(a.field_dir)
    classes = sorted(d.name for d in (pv / "train").iterdir() if d.is_dir())
    art = Path(a.artifacts)
    art.mkdir(parents=True, exist_ok=True)

    # 1. Mahalanobis on PV train + field train features.
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(cfg["model"]["name"], cfg["model"]["num_classes"], pretrained=False)
    model.load_state_dict(torch.load(a.weights, map_location="cpu"))
    model.eval().to(device)
    fit = list_samples(pv / "train", classes) + list_samples(field / "train", classes)
    tf = build_transform(size, train=False)
    _, feats = extract(model, [p for p, _ in fit], tf, device, a.batch, a.workers)
    maha = Mahalanobis(normalize=True).fit(feats, np.array([lbl for _, lbl in fit]))
    print(f"Mahalanobis fitted on {len(fit)} images (PV train + field train)")

    head = ClassifierWithOOD(model.cpu(), maha.means, maha.prec).eval()
    fp32, int8 = str(art / "model_ood.onnx"), str(art / "model_ood.int8.onnx")
    kwargs = dict(input_names=["input"], output_names=["logits", "ood_score"],
                  dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"},
                                "ood_score": {0: "batch"}}, opset_version=17)
    x = torch.randn(1, 3, size, size)
    try:
        torch.onnx.export(head, x, fp32, dynamo=False, **kwargs)
    except TypeError:
        torch.onnx.export(head, x, fp32, **kwargs)
    quantize(fp32, int8, [str(pv / "val"), str(field / "val")], per_class=8, size=size,
             op_types=["Conv"])

    # 2-3. Evaluation sets (all through the deployed INT8 model).
    tmp = Path(a.tmp)
    sets = {
        "pv_val": list_samples(pv / "val", classes),
        "field_val": list_samples(field / "val", classes),
        "pv_test": list_samples(pv / "test", classes),
        "pd_test": list_samples(Path(a.pd_test), classes),
        "synthetic": [(p, -1) for p in make_synthetic(tmp / "synthetic", a.synthetic_n)],
    }
    if a.cifar_n > 0:  # 0 skips the CIFAR-10 download (local smoke tests)
        sets["cifar10"] = [(p, -1) for p in export_cifar10(tmp / "cifar_png", a.cifar_n)]
    for k, v in sets.items():
        print(f"{k}: {len(v)} images")
    outs = run_sets(int8, sets, size, a.batch, a.threads)
    labels = {k: v["labels"] for k, v in outs.items()}
    preds = {k: v["logits"].argmax(1) for k, v in outs.items()}
    methods = {
        "MSP": lambda o: msp_score(o["logits"]),
        "Energy": lambda o: energy_score(o["logits"]),
        "Mahalanobis-L2": lambda o: o["maha"],
    }
    results = {}
    for m, fn in methods.items():
        s = {k: fn(v) for k, v in outs.items()}
        t_pv = threshold_at_tpr(s["pv_val"], a.tpr)
        t_field = threshold_at_tpr(s["field_val"], a.tpr)
        results[m] = {**evaluate_scores(s, labels, preds, min(t_pv, t_field)),
                      "threshold_pv_val": t_pv, "threshold_field_val": t_field}

    # Week-8 deployed model on the same held-out sets, with its own shipped threshold.
    baseline = None
    if a.baseline_dir:
        bdir = Path(a.baseline_dir)
        bthr = json.loads((bdir / "ood_threshold.json").read_text())
        held = {k: sets[k] for k in (*ID_SETS, *OOD_SETS) if k in sets}
        bouts = run_sets(str(bdir / "model_ood.int8.onnx"), held, size, a.batch, a.threads)
        baseline = evaluate_scores({k: v["maha"] for k, v in bouts.items()},
                                   {k: v["labels"] for k, v in bouts.items()},
                                   {k: v["logits"].argmax(1) for k, v in bouts.items()},
                                   bthr["threshold"])

    chosen = "Mahalanobis-L2"
    thr = {"method": "mahalanobis_l2", "threshold": results[chosen]["threshold"],
           "tpr_target": a.tpr, "val_accept": results[chosen]["pv_val_accept"],
           "field_val_accept": results[chosen]["field_val_accept"],
           "model_file": Path(int8).name, "model_sha256": sha16(int8)}
    (art / "ood_threshold.json").write_text(json.dumps(thr, indent=2))

    # 4. Report.
    train_md, train_data = training_table(a.runs, a.baseline_results)
    rep = Path(a.out)
    rep.mkdir(parents=True, exist_ok=True)
    meta = {"tpr_target": a.tpr, "sizes": {k: len(v) for k, v in sets.items()},
            "model_mb": {"fp32": Path(fp32).stat().st_size / 1e6,
                         "int8": Path(int8).stat().st_size / 1e6}}
    (rep / "results.json").write_text(json.dumps(
        {"meta": meta, "training": train_data, "results": results, "week8_model": baseline,
         "deployed": thr}, indent=2))

    def ood_row(name, r):
        return (f"| {name} | {pct(r['pv_test_accept'])} | {pct(r['pd_test_accept'])} | "
                f"{pct(r.get('synthetic_reject'))} | {pct(r.get('cifar10_reject'))} | "
                f"{pct(r['pd_test_acc_all'])} | {pct(r['pd_test_acc_accepted'])} | "
                f"{pct(r['pd_test_accepted_and_right'])} |")

    lines = ["## Classifier (held-out test sets)", "", train_md, "",
             "## Deployed service (INT8 model + OOD threshold)", "",
             f"Thresholds keep >= {a.tpr:.0%} of PlantVillage val **and** of PlantDoc field val. "
             f"PlantDoc test = {meta['sizes']['pd_test']} photos never used for training or "
             "thresholds.", "",
             "| Model / OOD method | PV test accepted | PD test accepted | Synthetic rejected |"
             " CIFAR-10 rejected | PD acc (all) | PD acc (accepted) | PD accepted & right |",
             "|---|---|---|---|---|---|---|---|"]
    if baseline:
        lines.append(ood_row("week 8 model, Mahalanobis-L2", baseline))
    for m, r in results.items():
        lines.append(ood_row(f"field model, {m}", r))
    table = "\n".join(lines)
    (rep / "results.md").write_text(table + "\n", encoding="utf-8")
    print(table)
    print("Deployed threshold:", thr)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/train_field.yaml")
    ap.add_argument("--weights", required=True)
    ap.add_argument("--data", default="data")
    ap.add_argument("--field-dir", default="data/plantdoc_field")
    ap.add_argument("--pd-test", default="data/plantdoc")
    ap.add_argument("--runs", nargs="*", default=[], help="training output dirs to tabulate")
    ap.add_argument("--baseline-results", default="reports/week2/results.json")
    ap.add_argument("--baseline-dir", help="week-8 model_ood.int8.onnx + ood_threshold.json")
    ap.add_argument("--artifacts", default="artifacts")
    ap.add_argument("--out", default="reports/week13")
    ap.add_argument("--tmp", default="/tmp/ood_sets")
    ap.add_argument("--tpr", type=float, default=0.95)
    ap.add_argument("--synthetic-n", type=int, default=500)
    ap.add_argument("--cifar-n", type=int, default=2000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--threads", type=int, default=4)
    main(ap.parse_args())
