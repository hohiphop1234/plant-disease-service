Latency target: p95 <= 200 ms.

| Users | Throughput (req/s) | p50 (ms) | p95 (ms) | p99 (ms) | Failures | Meets target |
|---|---|---|---|---|---|---|
| 1 | 80.9 | 12 | 14 | 16 | 0 | yes |
| 2 | 116.8 | 15 | 21 | 26 | 0 | yes |
| 4 | 159.9 | 18 | 30 | 35 | 0 | yes |
| 8 | 176.3 | 24 | 54 | 63 | 0 | yes |
| 16 | 193.2 | 31 | 94 | 120 | 0 | yes |
| 32 | 173.8 | 47 | 190 | 240 | 0 | yes |

Highest load within target: 173.8 req/s at 32 concurrent users (p95 190 ms).
Peak throughput: 193.2 req/s at 16 users (p95 94 ms).
