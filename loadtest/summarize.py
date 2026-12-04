"""Summarise a stepped Locust run (``--csv <prefix>``) per concurrency level.

For each user count: throughput and latency percentiles computed from the requests completed
while that many users were active (difference of cumulative counters, last snapshot of the
step for percentiles), plus the highest step that still meets the latency target.

  python -m loadtest.summarize out/run --p95-ms 200
"""
import argparse
import csv
from pathlib import Path


def read_history(prefix: str) -> list[dict]:
    with open(f"{prefix}_stats_history.csv", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["Name"] == "Aggregated"]
    return rows


def pct(row: dict, key: str) -> float | None:
    v = row.get(key, "N/A")
    return float(v) if v not in ("", "N/A") else None


def per_step(rows: list[dict], warmup_s: int = 5) -> list[dict]:
    steps: dict[int, list[dict]] = {}
    for r in rows:
        users = int(r["User Count"])
        if users:
            steps.setdefault(users, []).append(r)
    out = []
    for users, rs in steps.items():
        t0 = int(rs[0]["Timestamp"])
        rs = [r for r in rs if int(r["Timestamp"]) - t0 >= warmup_s] or rs
        first, last = rs[0], rs[-1]
        dt = max(int(last["Timestamp"]) - int(first["Timestamp"]), 1)
        done = int(last["Total Request Count"]) - int(first["Total Request Count"])
        fails = int(last["Total Failure Count"]) - int(first["Total Failure Count"])

        out.append({"users": users, "rps": done / dt, "requests": done, "failures": fails,
                    "p50_ms": pct(last, "50%"), "p95_ms": pct(last, "95%"),
                    "p99_ms": pct(last, "99%")})
    return sorted(out, key=lambda s: s["users"])


def to_markdown(steps: list[dict], p95_target: float) -> str:
    lines = [f"Latency target: p95 <= {p95_target:.0f} ms.", "",
             "| Users | Throughput (req/s) | p50 (ms) | p95 (ms) | p99 (ms) | Failures "
             "| Meets target |",
             "|---|---|---|---|---|---|---|"]
    best = None
    for s in steps:
        ok = s["p95_ms"] is not None and s["p95_ms"] <= p95_target and s["failures"] == 0
        if ok:
            best = s
        lines.append(f"| {s['users']} | {s['rps']:.1f} | {s['p50_ms']:.0f} | {s['p95_ms']:.0f} | "
                     f"{s['p99_ms']:.0f} | {s['failures']} | {'yes' if ok else 'no'} |")
    lines.append("")
    lines.append(f"Highest load within target: {best['rps']:.1f} req/s at {best['users']} "
                 f"concurrent users (p95 {best['p95_ms']:.0f} ms)." if best
                 else "No step met the target.")
    peak = max(steps, key=lambda s: s["rps"])
    lines.append(f"Peak throughput: {peak['rps']:.1f} req/s at {peak['users']} users "
                 f"(p95 {peak['p95_ms']:.0f} ms).")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("prefix")
    ap.add_argument("--p95-ms", type=float, default=200)
    ap.add_argument("--out")
    a = ap.parse_args()
    report = to_markdown(per_step(read_history(a.prefix)), a.p95_ms)
    print(report)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(report + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
