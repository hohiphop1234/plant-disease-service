# Week 10: public demo on Hugging Face Spaces

**Live demo:** https://huggingface.co/spaces/hovip1285/plant-disease-service
(direct app URL: https://hovip1285-plant-disease-service.hf.space)

## How it is deployed
- Gradio SDK Space on free **ZeroGPU** hardware. Docker Spaces and the free `cpu-basic` tier
  need a PRO subscription for this account, so the Space runs on ZeroGPU but inference is
  ONNX Runtime on CPU; a never-called `@spaces.GPU` placeholder satisfies ZeroGPU's startup check.
- The Space holds only `app.py`, `requirements.txt`, `serving.yaml`, `labels.json`,
  `model_ood.int8.onnx` (12.5 MB) and `ood_threshold.json` (copies in `deploy/hf_space/`).
  `requirements.txt` installs this repository from GitHub at a pinned commit, so the Space
  runs exactly the tested code.
- Gradio owns the server (the platform proxies port 7860); the UI is at `/` and the REST API
  from `src/serving/app.py` is mounted under `/api` (`/api/predict`, `/api/docs`,
  `/api/model-info`, `/api/metrics`, `/api/monitoring/summary`). UI and API share one
  prediction function, so both are logged and counted the same way.

## Checks against the live Space
| Request | Result |
|---|---|
| `GET /` (UI) | 200 |
| `GET /api/model-info` | `0.3.0-int8-ood`, sha256 `9df40fc430b04f3b`, threshold -1027.04 |
| PlantVillage tomato late blight | confident, Tomato___Late_blight (1.00), ood_score -462 |
| PlantDoc tomato late blight (field) | uncertain, Tomato___Late_blight (1.00), ood_score -1490 |
| Synthetic green ellipse | uncertain, Soybean___healthy (0.82), ood_score -3224 |
| Gradio UI function (`gradio_client`) | same answers as the REST API |

OOD scores differ slightly from the laptop run (-462 vs -441, -1490 vs -1386): INT8 kernels
differ between CPUs. Every decision is the same and far from the threshold.

## Latency
| Where measured | Value |
|---|---|
| Server-side decode + inference (`/api/metrics`, 33 requests) | mean 66 ms |
| Same on the Windows laptop (week 4/9) | p50 ~8-17 ms |
| End-to-end from the laptop over the internet, `POST /api/predict`, 30 calls | p50 934 ms, p95 951 ms |
| Gradio UI round trip via `gradio_client` (upload + queue + result) | 2.6-3.2 s |

- The shared ZeroGPU CPU is ~4-8x slower than the laptop for this model; network and the
  Hugging Face proxy add most of the ~0.9 s end-to-end time.
- **Cold start:** after a commit the Space was serving again ~50 s later (build cached,
  container start + model load). A wake-up from sleep (after 48 h idle) was not measured.

## Limitations
- Monitoring state (`/api/metrics`, rolling uncertain rate) lives in memory and resets when
  the Space restarts or sleeps; logs go to the Space's container log only.
- The free tier can be slow or queued under load; week 11 load-tests it.
