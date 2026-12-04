# Week 9: logging and monitoring

## What the API records
- **One JSON line per prediction** (stdout; also appended to `PREDICTION_LOG` if set):
  `ts, request_id, model_version, label, confidence, ood_score, status, latency_ms, image_w, image_h`.
  No image bytes and no uploaded filename are ever stored (a test checks the filename is absent).
  Each response carries the same `X-Request-ID` header.
- **`GET /metrics`** (Prometheus): `pds_predictions_total{status}`, `pds_predicted_label_total{label,status}`,
  `pds_request_errors_total{code}`, `pds_predict_latency_seconds` (histogram),
  `pds_confidence` (histogram), `pds_uncertain_rate{window="last_100"|"last_1000"|"last_15m"}`,
  `pds_model_info{version,ood_method}`.
- **`GET /monitoring/summary`**: uncertain rate over the same windows plus a per-minute timeline.
- **`scripts/drift_report.py`**: reads the JSONL log, splits it into buckets (N requests or N minutes)
  and raises an ALERT when a bucket's uncertain rate is significantly above the 5% baseline the
  threshold was calibrated for (one-sided binomial z > 3).

## Drift simulation (local, INT8 OOD model)
`scripts/simulate_traffic.py` sent 600 requests in four phases with a growing share of field photos.
Every request is a random crop / flip / brightness change of one PlantVillage image (lab) or one
PlantDoc image (field), so this demonstrates the monitoring plumbing, not detector accuracy
(that is in reports/week8).

| Phase | Requests | Field photos sent | Answered `uncertain` |
|---|---|---|---|
| 1 | 150 | 0% | 0% |
| 2 | 150 | 10% | 7% |
| 3 | 150 | 30% | 28% |
| 4 | 150 | 60% | 46% |

Drift report with 50-request buckets: see [drift_simulation.md](drift_simulation.md).
First ALERT at bucket 6, the first bucket of phase 3. Final `pds_uncertain_rate{window="last_100"}` = 0.49.
End-to-end p95 latency per bucket: 8-12 ms.

Observations
- **Mean confidence stayed at 1.000 in every bucket**, before and after the drift. Watching
  confidence alone would have shown nothing; the uncertain rate (from the OOD score) is what moves.
- A 10% shift (phase 2) is not flagged with 50-request buckets: it is within noise at that size.
  Bigger buckets (or a time window with enough traffic) are needed to catch small drifts.
- Augmented crops of the one field photo were flagged ~77% of the time (46% / 60%), lower than the
  99.5% on real PlantDoc images in week 8: crops and brightness changes of a single photo are a
  narrow, partly lab-like sample. Another reason not to read detector quality from this simulation.
