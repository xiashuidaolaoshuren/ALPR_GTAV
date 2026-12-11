# Web UI Design: React + FastAPI replacement for the Streamlit GUI

Date: 2026-12-11
Status: Draft for review

## 1. Goal

Replace the Streamlit GUI (`gui/`, plus its Electron wrapper) with a separate web UI:

- **Frontend** in `web/`: React, TypeScript, Vite, Tailwind CSS v4, shadcn/ui.
- **Backend** in `server/`: FastAPI, wrapping the existing `ALPRPipeline`.
- **Demo page** that can be deployed on its own, without a GPU.

Why: the Streamlit GUI is hard to customize, polls with `st.rerun()`, shows no annotated frames while processing, and cannot be deployed as a standalone demo.

## 2. Decisions (from brainstorming)

| Topic | Decision |
|---|---|
| Demo hosting | Static build of the frontend replays pre-processed sample clips. GitHub Pages by default (repo is already on GitHub). No GPU hosting. |
| Live processing | Runs on the user's own GPU machine. FastAPI serves the built frontend and the API from one origin (`http://localhost:8000`), avoiding CORS and browser local-network restrictions. |
| Live view | Progress, processing FPS and each newly recognized plate stream during processing. The annotated video plays when the job finishes. No annotated preview frames. |
| Old GUI | `gui/` (Streamlit and Electron) is removed after the new UI reaches parity. |
| Device | Chosen when the server starts (`--device cuda|cpu`). The UI shows it read-only. Jobs never reload models. |
| Extras in v1 | JSON/CSV export, single-image detection, job history, advanced settings. |
| Persistence | Job folders on disk. No database. |

## 3. Out of scope

- Hosted GPU backend, authentication, multi-user access, accounts.
- Live annotated preview frames, WebSocket control channel.
- Making the currently ignored config keys work (`detection.img_size`, `detection.max_det`, `tracking.min_hits`, `tracking.tracker_type`, `tracking.iou_threshold`, `pipeline.batch_size`, `pipeline.save_intermediate`, `recognition.use_textline_orientation`). The UI must not expose them.
- Fixing the OCR retrigger behavior (re-running OCR every frame while confidence is below threshold; failed OCR overwriting earlier good text).
- Editing `docs/report/` (the submitted course report).

## 4. Architecture

```mermaid
flowchart LR
  subgraph Web["web/ (Vite + React + TS + Tailwind v4 + shadcn/ui)"]
    UI["Pages: New job, Job, History, Image, Demo"] --> M{"build mode"}
    M -->|live| API
    M -->|demo| S["static samples: job.json, plates.json, annotated.mp4"]
  end
  subgraph Server["server/ (FastAPI)"]
    API["REST + SSE"] --> JM["Job manager: one worker, FIFO queue"]
    JM --> R["Video runner: reset, frames, draw, encode"]
    R --> P["ALPRPipeline (loaded once)"]
    API --> IMG["Image endpoint (shares the GPU lock)"]
    JM --> D[("outputs/jobs/ID/")]
  end
```

Two build modes of one frontend:

- **live**: the API base URL is the same origin; all pages enabled.
- **demo**: `VITE_MODE=demo`; only the Demo page is routed. It reads static files shaped exactly like API responses, so the results view is the same component in both modes.

## 5. Backend (`server/`)

### 5.1 Lifecycle

- At startup: load `configs/pipeline_config.yaml`, apply `--device`, construct one `ALPRPipeline`. Fail fast if models are missing.
- One worker thread processes jobs from a FIFO queue. One GPU, one job at a time.
- Single-image requests take the same GPU lock as the worker.

### 5.2 Per-job isolation

Each job gets a deep copy of the base config with the user's settings applied to `self.config` of the pipeline before the run. `process_frame` reads thresholds from `self.config` per frame, so no model reload is needed.

Before every job the runner calls a reset that clears **both** `ALPRPipeline.tracks`/`frame_count` **and** Ultralytics' ByteTrack state. `ALPRPipeline.reset()` does not currently clear ByteTrack state. This is the first implementation task and is done test-first. Ultralytics documents no reset API; the candidate is `model.predictor.trackers[0].reset()` (internal, version-dependent). It must be verified against the installed version, and the fallback is dropping `model.predictor` so it is rebuilt on the next `track()` call.

### 5.3 Job folder

```
outputs/jobs/<job_id>/
  job.json          # id, status, timestamps, settings, source filename, video info, error
  input.<ext>
  annotated.mp4     # H.264 when possible
  plates.json       # same schema as scripts/process_video.py export_json
  events.ndjson     # append-only event log used for SSE replay
```

`job_id` is a server-generated UUID; client filenames are never used as paths. Status values: `queued`, `running`, `done`, `failed`, `cancelled`.

### 5.4 Endpoints

| Method and path | Purpose |
|---|---|
| `GET /api/health` | Server status, active device, model loaded, FFmpeg available |
| `GET /api/settings` | Defaults, ranges and which advanced settings exist |
| `POST /api/jobs` | Multipart upload plus settings; returns the job |
| `GET /api/jobs` | History, newest first |
| `GET /api/jobs/{id}` | One job's metadata |
| `DELETE /api/jobs/{id}` | Delete a finished job's folder (refuses `running`) |
| `POST /api/jobs/{id}/cancel` | Cancel a queued or running job |
| `GET /api/jobs/{id}/events` | SSE stream |
| `GET /api/jobs/{id}/video` | Annotated video, HTTP range requests supported |
| `GET /api/jobs/{id}/plates.json` | Plate results |
| `GET /api/jobs/{id}/plates.csv` | Same data as CSV, using the existing exporter logic |
| `POST /api/images` | Single-image detection; returns plates and an annotated PNG |

SSE events: `progress` (frame, total, fps), `plate` (track id, text, confidence, first frame), `log`, `done`, `error`. Each event has an incrementing `id`; a reconnect with `Last-Event-ID` replays from `events.ndjson`. FastAPI has built-in SSE since 0.135.0 (`fastapi.sse.EventSourceResponse`); `sse-starlette` is the fallback if the installed FastAPI is older or lacks `Last-Event-ID` handling.

### 5.5 Single-image path

Uses `detect_plates` (non-tracking `model.predict`) and `recognize_text`, not `ALPRPipeline.process_frame`, so it never touches tracker state.

### 5.6 Reused code

- `ALPRPipeline`, `draw_tracks_on_frame`, `serialize_tracks`, `save_results_json` from `src/pipeline`.
- CSV/JSON export logic from `scripts/process_video.py`; extract shared helpers rather than duplicating.
- Codec fallback (avc1, H264, X264, then mp4v plus FFmpeg conversion) from `gui/utils/pipeline_wrapper.py`, moved into `server/` without Streamlit imports.

### 5.7 Errors

- Upload rejected before queueing: unsupported extension (`mp4`, `avi`, `mov`, `mkv`), size over 500 MB, or a file OpenCV cannot open.
- A job found `running` after a server restart is marked `failed` with a restart message.
- Missing FFmpeg: job completes, `job.json` carries a warning that the video may not play in browsers.
- Pipeline exceptions mark the job `failed`, store the message, and emit `error`; the worker continues with the next job.
- Cancelling stops at the next frame boundary.

## 6. Frontend (`web/`)

### 6.1 Stack

Vite, React, TypeScript, Tailwind CSS v4 via `@tailwindcss/vite`, shadcn/ui, React Router, TanStack Query for REST, the browser `EventSource` for live updates. Pin exact versions when scaffolding; some published install guides are out of date.

### 6.2 Pages

- **New job**: upload, the five basic settings (confidence, IOU, OCR interval, minimum OCR confidence, plus advanced section), start button, server device shown read-only.
- **Job**: live progress, FPS, live plate list and log while running; on completion the results view.
- **Results view** (shared with Demo): video player, plate table (click a plate to seek to its first frame), JSON and CSV download, video download.
- **History**: list of jobs with status, open, delete.
- **Image**: upload one image, see annotated result and recognized plates.
- **Demo** (demo build only): sample picker over static clips and their results.

### 6.3 Settings exposed

Basic: `detection.confidence_threshold`, `detection.iou_threshold`, `tracking.ocr_interval`, `recognition.min_conf`.
Advanced (each verified as read by the code before it is shown): `recognition.regex`, `tracking.ocr_confidence_threshold`, `tracking.max_age`, `preprocessing.enable_enhancement`, and the preprocessing keys consumed by `preprocess_plate`. Server-provided via `GET /api/settings`, so the frontend renders what the backend declares.

### 6.4 Demo samples

A script runs chosen clips through the same job runner and copies the job folders (`job.json`, `plates.json`, `annotated.mp4`) into `web/public/samples/`, plus an index. Sample size must be small enough for a static host; the spec for the script sets a per-clip duration/size cap.

## 7. Removal

After parity: delete `gui/` (Streamlit app and Electron), remove `streamlit` from `pyproject.toml` and `requirements.txt`, update `README.md`, `docs/user_guide.md`, `docs/troubleshooting.md` and `AGENTS.md` for the new launch commands. Leave `docs/report/` unchanged.

## 8. Testing

- **Backend**: pytest with FastAPI `TestClient` and a scripted fake pipeline (same style as `test_track_expiry`), covering job lifecycle, upload validation, cancel, restart recovery, SSE replay, range requests, and the reset-between-jobs behavior.
- **Reset behavior**: a unit test proving a second job starts with fresh track IDs and frame count, written before the fix.
- **Frontend**: Vitest and React Testing Library, mocked `EventSource` for the live hook, component tests for the results view with both API and static-sample data.
- **Real-GPU smoke test**: manual or marked slow; cannot run in CI without a GPU and weights.

## 9. Build order

Each step is independently usable.

1. Pipeline reset fix and the video job API (`server/`), with tests.
2. Live frontend: new job, job, results, history, exports, advanced settings.
3. Image detection endpoint and page.
4. Demo build, sample script and static hosting.
5. Remove Streamlit and Electron, update docs and `AGENTS.md`.

## 10. Open items

- Confirm the FastAPI version that is installed supports `fastapi.sse` and `Last-Event-ID`; otherwise add `sse-starlette`.
- Verify the ByteTrack reset mechanism against the installed Ultralytics version.
- Choose sample clips and size cap for the demo.
- Decide the Node toolchain version and package manager for `web/`.
