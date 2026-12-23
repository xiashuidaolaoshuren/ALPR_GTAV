# AGENTS.md

Guidance for AI coding agents working in this repository. Humans: see `README.md`.

## What this is

GTA V Automatic License Plate Recognition (course project, AIST4010). Video frames go through a three-stage pipeline:

1. **Detect + track** — fine-tuned YOLOv8n via Ultralytics `model.track(..., persist=True)` with ByteTrack.
2. **Track state** — one `PlateTrack` per track ID (`src/tracking/tracker.py`) decides when OCR runs.
3. **Recognize** — PaddleOCR 3.x on the cropped plate, then post-processing (look-alike character correction → regex `^\d{2}[A-Z]{3}\d{3}$` → candidate scoring). If OCR fails and `preprocessing.enable_enhancement` is on, it retries once on a CLAHE/sharpened crop.

`ALPRPipeline` (`src/pipeline/alpr_pipeline.py`) orchestrates all of it; `process_frame(frame)` is the single entry point and returns `Dict[int, PlateTrack]`.

## Layout

- `src/` — library code: `detection/`, `recognition/`, `tracking/`, `preprocessing/`, `pipeline/`, `utils/`.
- `configs/pipeline_config.yaml` — the one real config; `configs/examples/` are variants. Validated by `scripts/utils/validate_config.py`.
- `scripts/` — CLIs: `process_video.py`, `training/`, `evaluation/`, `inference/`, `annotation/`, `data_ingestion/`, `diagnostics/`, `profiling/`.
- `server/` — FastAPI backend for the web UI: video jobs with SSE progress, exports, the single-image endpoint, and the built frontend under `web/dist`.
- `web/` — React + TypeScript + Tailwind v4 + shadcn/ui frontend, with a live build and a static demo build (`npm run build:demo`).
- `tests/unit/`, `tests/integration/` — pytest. `tests/server/` covers the backend; `tests/smoke/` is the slow, real-GPU acceptance module.
- `docs/` — user/developer docs. `docs/report/` is the submitted course report; do not edit it unless asked.

## Environment

- Python 3.12 (`pyproject.toml` requires `>=3.12,<3.14`). Windows is the primary platform; use forward slashes or `pathlib`.
- There is no checked-in virtualenv. Dependencies are in `requirements.txt` / `pyproject.toml` (uv config targets CUDA 12.6 wheels on Windows).
- `datasets/`, `outputs/`, `runs/` and all `*.pt` weights except `models/detection/yolov8_finetuned_v2_best.pt` are gitignored and exist only on the author's machine. Never assume they exist in a fresh checkout, and never commit them.
- Import `torch` before `paddle`/`paddleocr` (legacy Windows DLL load-order workaround; note that with `torch 2.9.0+cu126` and `paddlepaddle-gpu` 3.x, `torch` bundles cuDNN `9.10.2.21` while `paddlepaddle-gpu` pulls `nvidia-cudnn-cu12` `9.5.1.17`—Windows deduplicates DLLs by basename, so loading both in one process hits `WinError 127` on `cudnn_cnn64_9.dll` regardless of import order).
- OCR runs on **CPU** with `paddlepaddle==3.2.2` + `paddleocr` 3.x. PyPI's Windows `paddlepaddle-gpu` stops at 2.6.2 (too old for PaddleOCR 3.x), Paddle 3.x GPU wheels from Paddle's `cu126` index collide with PyTorch's cuDNN 9 DLLs in the same process (`WinError 127`), and Paddle 3.3 CPU breaks OCR inference with a oneDNN PIR error. `recognition.use_gpu: true` therefore falls back to CPU with a warning.

## Commands

```bash
python -m pytest tests/unit                       # fast; runs without GPU, weights or video
python -m pytest tests/unit/test_tracking.py -k reactivates   # scoped single test
python -m pytest tests/integration/test_pipeline_integration.py -k track_expiry
python scripts/utils/validate_config.py configs/pipeline_config.yaml
python scripts/process_video.py --input in.mp4 --output out.mp4 --export-json r.json
python -m pytest tests/server tests/unit          # backend + library suites
python -m pytest tests/smoke -m slow             # real-GPU acceptance (locked .venv; needs weights and local footage)
cd web && npm test                                # frontend (Vitest)
cd web && npm run build                           # live frontend into web/dist
python -m server --device cuda                    # web UI at http://127.0.0.1:8000 (--device cpu, --host, --port)
cd web && npm run build:demo                      # static demo build (no server needed)
```

Many tests in `tests/integration/test_full_pipeline.py` need PaddleOCR, the weights and local footage; they fail or skip elsewhere. State which tests you actually ran and which could not run.

## Conventions

- PEP 8, 100-char lines, type hints on signatures, Google-style docstrings.
- Import mandatory dependencies directly and let `ImportError` surface; do not wrap critical imports in `try/except` that softens the failure.
- Reuse existing scripts and utilities before writing new ones (e.g. `src/pipeline/utils.py` for drawing/serializing tracks, exporters in `scripts/process_video.py`).
- Conventional Commits (`fix:`, `feat:`, `docs:`, `refactor:`, `test:`). Do not commit unrelated working-tree changes.
- Behavior changes follow test-first (failing scoped test, then the minimal fix). Mock only true external boundaries (model loading, OCR); prefer real code paths.

## Pitfalls (learned the hard way)

- **Config keys must match the code.** `recognition.min_conf` is the correct key (a past `min_con` typo silently ignored it). Several validated keys are still **not read by the pipeline**: `detection.img_size`, `detection.max_det`, `tracking.min_hits`, `tracking.tracker_type` (`bytetrack.yaml` is hard-coded), `tracking.iou_threshold`, `pipeline.batch_size`, `pipeline.save_intermediate`, `recognition.use_textline_orientation` (code reads `use_angle_cls`). Do not document or expose them as working without wiring them up first.
- **Track lifetime.** `PlateTrack.update()` reactivates a track and clears `consecutive_misses`; `mark_lost()` increments it. `cleanup_lost_tracks(tracks, max_age)` removes a track only after `max_age` consecutive misses. `age` counts frames seen, not frames missed.
- **State leaks between videos.** `ALPRPipeline.reset()` now clears tracks, the frame counter, and Ultralytics' ByteTrack state (`detection_model.predictor.trackers`, `persist=True`), so a second video starts at track ID 1. If Ultralytics changes that internal layout, `reset()` raises `RuntimeError` rather than silently carrying IDs over.
- **OCR retriggers.** `should_run_ocr` re-runs OCR every frame while text exists with confidence below `ocr_confidence_threshold`, and a failed OCR overwrites earlier good text with `None`. Known, not yet fixed.
- `scripts/` is imported from `src/pipeline` for config validation; keep that import working.
- README and some docs describe config keys and scripts that do not exist (`image_size`, `rec_batch_num`, `compare_configurations.py`, `shrimp-rules.md`). Verify against the code, not the README.

## Web UI

The web UI (`server/` + `web/`) replaced the Streamlit GUI. Design decisions: the static demo build is hosted without a server, while live processing runs on the local GPU machine; SSE carries live progress and plates; job folders under `outputs/jobs` are the history; the device is chosen when the server starts. Specs and plans live in `docs/superpowers/`. Keep the job runner and the static demo in sync (`tests/server` and `web/src` cover both).
