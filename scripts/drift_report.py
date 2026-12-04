"""Drift report from the API's JSONL prediction log.

Splits the log into consecutive buckets (N requests each, or N minutes each) and flags a
bucket when its uncertain rate is significantly above the expected baseline. The baseline is
what the threshold was calibrated for: ~5% of in-distribution images are uncertain (95% TPR).

Usage: python -m scripts.drift_report logs/predictions.jsonl --bucket-requests 50
"""
import argparse
import json
import math
from datetime import datetime
from pathlib import Path


def load(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def bucketize(rows: list[dict], requests: int | None = None, minutes: int | None = None):
    if requests:
        return [rows[i : i + requests] for i in range(0, len(rows), requests)]
    buckets: dict[int, list[dict]] = {}
    t0 = datetime.fromisoformat(rows[0]["ts"]).timestamp()
    for r in rows:
        k = int((datetime.fromisoformat(r["ts"]).timestamp() - t0) // (minutes * 60))
        buckets.setdefault(k, []).append(r)
    return [buckets[k] for k in sorted(buckets)]


def z_score(k: int, n: int, p0: float) -> float:
    """One-sided binomial z (normal approximation) for k uncertain out of n vs rate p0."""
    return (k - n * p0) / math.sqrt(n * p0 * (1 - p0))


def analyse(buckets, baseline: float, z_alert: float) -> list[dict]:
    out = []
    for i, b in enumerate(buckets):
        k = sum(r["status"] == "uncertain" for r in b)
        z = z_score(k, len(b), baseline)
        out.append({
            "bucket": i, "start": b[0]["ts"], "requests": len(b), "uncertain": k,
            "rate": k / len(b), "z": z, "alert": z > z_alert,
            "mean_confidence": sum(r["confidence"] for r in b) / len(b),
            "p95_latency_ms": sorted(r["latency_ms"] for r in b)[int(0.95 * (len(b) - 1))],
        })
    return out


def to_markdown(rows: list[dict], baseline: float, z_alert: float) -> str:
    lines = [
        f"Baseline uncertain rate {baseline:.0%} (threshold calibrated for 95% acceptance); "
        f"ALERT when z > {z_alert}.",
        "",
        "| Bucket | Start (UTC) | Requests | Uncertain | Rate | z | Mean conf. "
        "| p95 latency (ms) | |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        bar = "#" * round(r["rate"] * 20)
        lines.append(
            f"| {r['bucket']} | {r['start'][:19]} | {r['requests']} | {r['uncertain']} | "
            f"{r['rate']:.0%} `{bar:<20}` | {r['z']:.1f} | {r['mean_confidence']:.3f} | "
            f"{r['p95_latency_ms']:.1f} | {'**ALERT**' if r['alert'] else ''} |")
    first = next((r for r in rows if r["alert"]), None)
    lines += ["", f"First alert: bucket {first['bucket']} ({first['start'][:19]})."
              if first else "No drift alert."]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("log")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--bucket-requests", type=int)
    g.add_argument("--bucket-minutes", type=int, default=60)
    ap.add_argument("--baseline", type=float, default=0.05)
    ap.add_argument("--z-alert", type=float, default=3.0)
    ap.add_argument("--out", help="write the markdown report here")
    a = ap.parse_args()

    rows = load(a.log)
    buckets = bucketize(rows, a.bucket_requests, None if a.bucket_requests else a.bucket_minutes)
    report = to_markdown(analyse(buckets, a.baseline, a.z_alert), a.baseline, a.z_alert)
    print(report)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(report + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
