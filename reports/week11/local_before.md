Latency target: p95 <= 200 ms.

| Users | Throughput (req/s) | p50 (ms) | p95 (ms) | p99 (ms) | Failures | Meets target |
|---|---|---|---|---|---|---|
| 1 | 82.2 | 12 | 14 | 16 | 0 | yes |
| 2 | 88.8 | 19 | 25 | 27 | 0 | yes |
| 4 | 88.5 | 22 | 48 | 52 | 0 | yes |
| 8 | 70.8 | 25 | 120 | 160 | 0 | yes |
| 16 | 82.7 | 44 | 200 | 220 | 0 | yes |
| 32 | 91.2 | 52 | 360 | 380 | 0 | no |

Highest load within target: 82.7 req/s at 16 concurrent users (p95 200 ms).
Peak throughput: 91.2 req/s at 32 users (p95 360 ms).
