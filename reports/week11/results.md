# Week 11: load test

Tool: Locust (`loadtest/locustfile.py`), closed loop: each simulated user sends a request as soon
as the previous answer arrives, so "users" = requests in flight. Concurrency steps up every 30 s;
the first 5 s of each step are ignored. Images are generated leaf-like JPEGs (256-600 px).
`python -m loadtest.summarize <csv prefix> --p95-ms <target>` produces the tables.

## Local API (Windows laptop, 16 logical CPUs, 1 uvicorn worker, INT8 OOD model)
Target: p95 <= 200 ms. Locust runs on the same machine, so it competes for CPU.

### Before: inference ran on the event loop
| Users | req/s | p50 (ms) | p95 (ms) | p99 (ms) | Failures |
|---|---|---|---|---|---|
| 1 | 82.2 | 12 | 14 | 16 | 0 |
| 2 | 88.8 | 19 | 25 | 27 | 0 |
| 4 | 88.5 | 22 | 48 | 52 | 0 |
| 8 | 70.8 | 25 | 120 | 160 | 0 |
| 16 | 82.7 | 44 | 200 | 220 | 0 |
| 32 | 91.2 | 52 | **360** | 380 | 0 |

Throughput was flat at ~85 req/s from 1 to 32 users while p95 grew with the queue: `/predict`
is an `async def` and called ONNX Runtime directly, which blocks the event loop, so requests
were processed one at a time.

### After: decode + inference in the threadpool (`run_in_threadpool`)
| Users | req/s | p50 (ms) | p95 (ms) | p99 (ms) | Failures |
|---|---|---|---|---|---|
| 1 | 80.9 | 12 | 14 | 16 | 0 |
| 2 | 116.8 | 15 | 21 | 26 | 0 |
| 4 | 159.9 | 18 | 30 | 35 | 0 |
| 8 | 176.3 | 24 | 54 | 63 | 0 |
| 16 | **193.2** | 31 | 94 | 120 | 0 |
| 32 | 173.8 | 47 | 190 | 240 | 0 |

- Peak throughput **91 -> 193 req/s (2.1x)**; at 16 users p95 200 -> 94 ms.
- Answer: **~190 req/s while p95 stays under 200 ms** (32 users is the edge at 190 ms).
- Beyond 16 users throughput drops slightly: ONNX Runtime already uses several cores per
  request, so more parallel requests start fighting for CPU (and with Locust itself).

## Hugging Face Space (free ZeroGPU hardware, CPU inference, over the internet)
Target: p95 <= 2 s. Stopped at 8 users to stay a polite user of a shared free service.

| Users | req/s | p50 (ms) | p95 (ms) | p99 (ms) | Failures |
|---|---|---|---|---|---|
| 1 | 3.0 | 300 | 400 | 1100 | 0 |
| 2 | 6.3 | 300 | 400 | 600 | 0 |
| 4 | 12.5 | 300 | 400 | 490 | 0 |
| 8 | 21.5 | 310 | 410 | 500 | 0 |

- Throughput still grows linearly at 8 users with flat latency, so the Space's limit is higher
  than tested; latency here is dominated by the network round trip from the laptop (~300 ms).
- The week-10 `curl` figure (~0.9 s) is higher because it opened a new TLS connection per call
  and sent a larger real photo; Locust reuses connections.

## Notes
- A first Space run reported 100% failures in ~1 ms: Git Bash had rewritten `/api/predict`
  into a Windows path, so no request ever left the laptop. Fixed with `MSYS_NO_PATHCONV=1`.
- All numbers are single runs; expect some variance between runs.
