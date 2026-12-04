Latency target: p95 <= 2000 ms.

| Users | Throughput (req/s) | p50 (ms) | p95 (ms) | p99 (ms) | Failures | Meets target |
|---|---|---|---|---|---|---|
| 1 | 3.0 | 300 | 400 | 1100 | 0 | yes |
| 2 | 6.3 | 300 | 400 | 600 | 0 | yes |
| 4 | 12.5 | 300 | 400 | 490 | 0 | yes |
| 8 | 21.5 | 310 | 410 | 500 | 0 | yes |

Highest load within target: 21.5 req/s at 8 concurrent users (p95 410 ms).
Peak throughput: 21.5 req/s at 8 users (p95 410 ms).
