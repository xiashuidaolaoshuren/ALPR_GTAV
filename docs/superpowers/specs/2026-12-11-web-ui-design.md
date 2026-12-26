# Web UI Design: React + FastAPI replacement for the Streamlit GUI

Date: 2026-12-11  
Status: Revised following design review

## 1. Goal

Replace the Streamlit GUI (`gui/`, plus its Electron wrapper) with a separate web UI:

- **Frontend** in `web/`: React, TypeScript, Vite, Tailwind CSS v4, shadcn/ui.
- **Backend** in `server/`: FastAPI, wrapping the existing `ALPRPipeline`.
- **Demo page** that can be deployed on its own, without a GPU.

The Streamlit GUI is hard to customize, polls with `st.rerun()`, shows no annotated frames while processing, and cannot be deployed as a standalone demo.

## 2. Decisions

| Topic | Decision |
|---|---|
| Demo hosting | A static frontend shows completed, preprocessed sample clips. Deployed on Vercel; no GPU hosting. |
| Live processing | Runs on the user's machine. FastAPI serves the built frontend and API from one origin (`http://localhost:8000`). |
| Live view | Stream progress, processing FPS, recognized track updates, and logs. Play the annotated video when the job finishes; no annotated preview frames. |
| Results | One row per recognized track, with its highest-confidence valid reading. A track is a sighting, not a verified vehicle identity. |
| Old GUI | Remove `gui/` only after the acceptance gate in section 7. |
| Device | Selected at server start (`--device cuda|cpu`); report actual detection and OCR devices separately. Jobs never reload models. |
| Extras in v1 | Summary and detailed exports, single-image detection, job history, advanced settings. |
| Persistence | Job folders on disk; no database. |

## 3. Out of scope

- Hosted GPU backend, authentication, multi-user access, accounts.
- Live annotated preview frames, WebSocket control channel, and simulated live demo replay.
- Making the currently ignored config keys work (`detection.img_size`, `detection.max_det`, `tracking.min_hits`, `tracking.tracker_type`, `tracking.iou_threshold`, `pipeline.batch_size`, `pipeline.save_intermediate`, `recognition.use_textline_orientation`). The UI must not expose them.
- Fixing the OCR retrigger behavior (re-running OCR every frame while confidence is below threshold; failed OCR overwriting earlier good text). The separate results summary retains valid readings without changing pipeline behavior.
- Editing `docs/report/` (the submitted course report).

## 4. Architecture

```mermaid
flowchart LR
  subgraph Web["web/ (Vite + React + TS + Tailwind v4 + shadcn/ui)"]
    UI["Pages: New job, Job, History, Image, Demo"] --> M{"build mode"}
    M -->|live| API
    M -->|demo| S["static completed samples and exports"]
  end
  subgraph Server["server/ (FastAPI)"]
    API["REST + SSE"] --> JM["Job manager: one worker, FIFO queue"]
    JM --> R["Video runner: reset, frames, draw, encode"]
    R --> P["ALPRPipeline: video detector and OCR"]
    API --> IMG["Image endpoint: dedicated detector, shared OCR"]
    JM --> D[("outputs/jobs/ID/")]
  end
```

Two build modes of one frontend:

- **live**: the API base URL is the same origin; all live pages are enabled.
- **demo**: `VITE_MODE=demo`; only the Demo page is routed. Static metadata and summaries use the same shapes as API responses, so both modes share the results view.

## 5. Backend (`server/`)

### 5.1 Lifecycle and devices

- At startup, load `configs/pipeline_config.yaml`, apply `--device`, and construct one video `ALPRPipeline` and a separate image detector. Load each model once; fail fast if required models are missing.
- `--device cpu` forces detection and OCR to CPU. With `--device cuda`, allow OCR to fall back to CPU if it cannot use CUDA while detection uses CUDA. Health and the UI report the actual device of each stage and warn about the OCR fallback.
- One worker thread processes video jobs in FIFO submission order. A shared inference lock prevents image and video requests from using the models concurrently.
- Image requests do not wait behind a video: if inference is busy, return a clear busy response. The frontend retains the selected image for retry. The server enforces this even if a request races with the worker.

### 5.2 Per-job isolation

Each job gets a deep copy of the base config with the user's settings applied to the pipeline before the run. `process_frame` reads thresholds from `self.config` per frame, so no model reload is needed.

Before every job the runner resets **both** `ALPRPipeline.tracks`/`frame_count` **and** Ultralytics' ByteTrack state. `ALPRPipeline.reset()` does not currently clear ByteTrack state. This is the first implementation task and is done test-first.

Source inspection of locally installed Ultralytics 8.3.232 found a tracker `reset()` that clears tracked, lost and removed tracks, the frame counter, and IDs. Access via `model.predictor.trackers[0].reset()` is internal and version-dependent. The repository lockfile specifies a different version, so verify the mechanism against the locked environment and with real tracking. Do not assume replacing `model.predictor` is safe without testing callback registration and subsequent jobs.

### 5.3 Results and exports

- A **track** is one tracker-assigned sighting within one job. Two tracks with identical text remain separate rows; a returning vehicle may get a new track ID.
- Only tracks with at least one valid OCR reading appear in the live list and final table. Create the row on the first valid reading and retain it after the track leaves. Zero recognized tracks is a successful empty result, not a processing failure.
- The **best reading** is the valid text with the highest raw OCR confidence observed for that track. Replace it only for a strictly higher raw score; the earlier reading wins an exact tie. Lower-confidence and empty readings do not erase it. This aggregation does not change OCR or the pipeline's current track state.
- Persist a per-track summary containing the track ID, best text and raw confidence, sighting start frame, and the frame of the best reading. The row's text, confidence, and seek target update together; clicking it seeks to the best-reading frame. Use the same persisted summary for live/reopened results, static samples, and the summary CSV. Scores may be rounded for display, but not for choosing the winner.
- Offer a summary CSV matching the table and detailed per-frame JSON and CSV using the existing CLI export schemas. Detailed exports include active tracks without valid text and can contain many observations per track. Preserve their existing confidence rounding and leave CLI behavior unchanged. Do not reconstruct the winning summary from rounded detailed exports.

### 5.4 Job folder and retention

```text
outputs/jobs/<job_id>/
  job.json          # ID, status, timestamps, settings, source filename, video info, errors/warnings
  input.<ext>       # server copy retained only while queued or running
  annotated.mp4     # H.264 when possible; optional if video creation fails
  summary.json      # persisted per-track winning readings and seek frames
  summary.csv       # one row per recognized track
  plates.json       # detailed per-frame schema of scripts/process_video.py export_json
  plates.csv        # detailed per-frame CLI CSV schema
  events.ndjson     # event log used for SSE replay
```

`job_id` is a server-generated UUID; client filenames are never used as paths. Status values are `queued`, `running`, `done`, `failed`, and `cancelled`. The server removes its uploaded input copy when a job ends, including after restart recovery marks it failed; the user's original file is untouched. Retrying requires another upload.

A `running` job has a processing phase and a non-cancellable finalizing phase for video conversion and exports. A completed analysis with usable data but a missing or corrupt video is `done` with a warning; expose the data and disable playback, seeking, and video download. A valid video that may be browser-incompatible remains downloadable with a warning.

### 5.5 Endpoints

| Method and path | Purpose |
|---|---|
| `GET /api/health` | Server status, actual detection and OCR devices, model status, FFmpeg availability, and inference busy state |
| `GET /api/settings` | Defaults, ranges and available advanced settings |
| `POST /api/jobs` | Multipart upload plus settings; returns the job |
| `GET /api/jobs` | History, newest first |
| `GET /api/jobs/{id}` | Job metadata and persisted summary when available |
| `DELETE /api/jobs/{id}` | Delete a terminal job and its folder; refuse queued or running jobs |
| `POST /api/jobs/{id}/cancel` | Cancel a queued job or a running job still processing frames; reject during finalization |
| `GET /api/jobs/{id}/events` | SSE stream |
| `GET /api/jobs/{id}/video` | Annotated video, with HTTP range support when available |
| `GET /api/jobs/{id}/summary.csv` | Recognized-track summary matching the table |
| `GET /api/jobs/{id}/plates.json` | Detailed per-frame JSON |
| `GET /api/jobs/{id}/plates.csv` | Detailed per-frame CSV |
| `POST /api/images` | Single-image detection; returns plates and an annotated PNG, or a busy response |

SSE events include `progress` (frame, total, FPS and phase), `plate` (track ID, best text, raw confidence, sighting start and best-reading frame), `log`, `done`, and `error`. Emit a `plate` event when a row is created or its best reading improves; clients update rows by track ID. Each event has an incrementing `id`; a reconnect with `Last-Event-ID` replays from `events.ndjson`. Add `sse-starlette` explicitly and implement replay in the server. The locally installed FastAPI 0.128.0 lacks `fastapi.sse`.

Cancelled jobs expose status and progress only, not partial results or downloads. Reopening a cancelled job or reconnecting to its stream must not restore partial plate rows, including from the event log.

### 5.6 Single-image path

Use a separately loaded YOLO detector for `detect_plates` and the shared OCR model for `recognize_text`, not `ALPRPipeline.process_frame`. Share the inference lock with video jobs. A separate detector is required because Ultralytics tracking registers model callbacks that can also execute on later prediction calls; merely calling `predict()` on the video detector does not guarantee tracker isolation.

### 5.7 Reused code

- `ALPRPipeline`, `draw_tracks_on_frame`, `serialize_tracks`, `save_results_json` from `src/pipeline` where applicable.
- CSV/JSON export logic from `scripts/process_video.py`; extract shared helpers rather than duplicating. Ensure server export failures are surfaced rather than only logged.
- Codec fallback from `gui/utils/pipeline_wrapper.py`, moved into `server/` without Streamlit imports: when FFmpeg is available (on `PATH` or through `imageio-ffmpeg`), write mp4v frames and convert them with libx264; when FFmpeg is missing, try the direct OpenCV codecs avc1, H264, X264, then mp4v. If an FFmpeg conversion fails, fall back to the direct codecs before mp4v plus a browser warning. FFmpeg runs first because it writes about 5 Mbps where direct avc1 writes about 58 Mbps, which breaks the 10 MB demo sample cap.

### 5.8 Errors, recovery and cancellation

- Reject uploads before queueing for unsupported extension (`mp4`, `avi`, `mov`, `mkv`), size over 500 MB, or a file OpenCV cannot open.
- On restart, mark jobs found `running` as `failed` with a restart message. Restore queued jobs in submission order from their persisted inputs and settings; fail a job whose input is missing or invalid and continue with the queue.
- Missing FFmpeg, or a valid fallback video that may not play in browsers, produces a warning. If analysis and data exports succeed but video creation fails or yields corrupt output, mark the job `done` with a warning and preserve its data.
- Pipeline exceptions mark the job `failed`, store the message, and emit `error`; the worker continues with the next job.
- A queued job can be cancelled before it starts. A running job stops at the next frame boundary. Warn that partial results will not be available, discard those results, and retain only job status and progress.
- Reject cancellation once finalization starts, including races between the UI and server. Show finalization separately so 100% frame progress does not imply that downloads are ready.

## 6. Frontend (`web/`)

### 6.1 Stack

Vite, React, TypeScript, Tailwind CSS v4 via `@tailwindcss/vite`, shadcn/ui, React Router, TanStack Query for REST, and browser `EventSource` for live updates. Use Node 22 and npm; the reviewed environment has Node 22.19.0 and npm 10.9.3. Pin exact dependency versions when scaffolding.

### 6.2 Pages

- **New job**: upload, four basic settings, an advanced section, start button, and read-only actual detection/OCR devices and warnings.
- **Job**: live progress, FPS, recognized-track list, and log while processing; distinct finalizing phase; results on completion. Warn before cancellation that partial results will be discarded.
- **Results view** (shared with Demo): video player when available, recognized-track table, seek to the best-reading frame, summary CSV, detailed JSON and CSV, and video download when available. Show warnings and disable unavailable video actions.
- **History**: jobs with status, open and delete; cancelled jobs show status and progress without partial results.
- **Image**: upload one image and see annotated results and recognized plates. Show busy while inference is occupied; preserve the selection for retry.
- **Demo** (demo build only): choose a sample and open its completed results immediately, labeled **Preprocessed**. Do not simulate processing.

### 6.3 Settings exposed

Basic: `detection.confidence_threshold`, `detection.iou_threshold`, `tracking.ocr_interval`, `recognition.min_conf`.

Advanced (each verified as read by the code before it is shown): `recognition.regex`, `tracking.ocr_confidence_threshold`, `tracking.max_age`, `preprocessing.enable_enhancement`, and the preprocessing keys consumed by `preprocess_plate`. The server declares settings through `GET /api/settings`; the frontend renders what the backend declares.

### 6.4 Demo samples

Provide two contrasting samples: one clear daytime clip and one rainy nighttime clip. Each is at most 15 seconds and 10 MB total, including video and data exports. Load only the selected sample. Choose footage after reviewing recognition quality and suitability for public distribution; the presence of local footage is not permission to publish it.

A script runs chosen clips through the same job runner and copies the completed job metadata, persisted summary, summary CSV, detailed JSON and CSV, and annotated video into `web/public/samples/`, plus an index. All results and downloads work without a server. Use browser-playable video for published samples.

## 7. Legacy removal gate

Before deleting `gui/`, require automated backend and frontend acceptance tests and a real Windows GPU smoke test. The smoke test must process two videos with an image request between them, check tracker isolation and actual device reporting, and verify browser playback, seeking, downloads, restart recovery, and the static demo. The revised behavior in this spec, not exact duplication of the old GUI, defines parity.

After the gate passes: delete `gui/` (Streamlit and Electron), remove `streamlit` from `pyproject.toml` and `requirements.txt`, and update `README.md`, `docs/user_guide.md`, `docs/troubleshooting.md` and `AGENTS.md` for the new launch commands. Leave `docs/report/` unchanged.

## 8. Testing

- **Backend**: pytest with FastAPI `TestClient` and a scripted fake pipeline, covering job lifecycle, upload validation, FIFO restart recovery, cancellation and finalization cutoff, input cleanup, SSE replay, range requests, busy image requests, device reporting, warnings, and export failures.
- **Results**: test duplicate text across tracks, track expiry, empty OCR and lower-confidence readings, exact ties, raw scores that round identically, best-frame seeking, empty results, and agreement among live results, persisted summary, demo, and summary CSV. Verify detailed exports retain the CLI schemas.
- **Reset and image isolation**: write the reset test first; prove a second job starts with fresh track IDs and frame count. Test video → image → video for correct image detections and fresh tracking, including against the locked Ultralytics version.
- **Frontend**: Vitest and React Testing Library, mocked `EventSource`, and results tests with both API and static data. Cover cancellation, busy images, finalization, warnings, and unavailable video actions.
- **Real-GPU smoke test**: manual or marked slow; required for the removal gate and not assumed available in CI.

## 9. Build order

Each step is independently usable.

1. Pipeline reset fix and video job API (`server/`), with tests.
2. Live frontend: new job, job, results, history, exports, advanced settings.
3. Dedicated image detector, image endpoint and page, with isolation tests.
4. Demo build, sample script and static hosting.
5. After the removal gate passes, remove Streamlit and Electron and update docs and `AGENTS.md`.

## 10. Remaining verification

- Verify ByteTrack reset and video → image → video behavior in the locked environment and on the target GPU; source inspection alone is not a runtime test.
- Choose and review the actual demo clips, confirm their suitability for public distribution, and verify the per-sample caps and browser playback.
- Verify actual CUDA/CPU reporting, encoder availability, video integrity checks, and browser playback on the target Windows machine. FFmpeg was not found on the reviewed shell's PATH.
