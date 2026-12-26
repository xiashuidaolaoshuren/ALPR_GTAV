# Implementation plan: React + FastAPI web UI

**Spec:** [docs/superpowers/specs/2026-12-11-web-ui-design.md](../specs/2026-12-11-web-ui-design.md)
**Created:** 2026-12-12
**Goal scope:** One goal: replace the Streamlit GUI with `server/` (FastAPI job backend) and `web/` (React UI, live and static-demo builds), then remove `gui/` after an acceptance gate.

## Summary

Ships a FastAPI backend that wraps `ALPRPipeline` as a FIFO job queue with SSE progress, per-track best-reading summaries, exports, and a single-image endpoint. Also ships a React frontend (live build served from the same origin, demo build for static hosting) and, after a gate, the removal of `gui/`. Out of scope (spec §3): hosted GPU, auth, live annotated frames, wiring the ignored config keys, fixing OCR retrigger behavior, editing `docs/report/`.

Order is **backend-first**: the results/cancel/recovery contracts constrain what the UI can promise. Frontend work starts after the backend slice's exit check.

## Discovery notes

- **Reuse:**
  - `ALPRPipeline` (`src/pipeline/alpr_pipeline.py`): `process_frame`, `reset`, per-frame `self.config` reads.
  - `draw_tracks_on_frame`, `serialize_tracks`, `save_results_json` (`src/pipeline/utils.py`).
  - `VideoReader` / `VideoWriter` (`src/utils/video_io.py`).
  - `load_detection_model`, `detect_plates` (`src/detection/model.py`); `load_ocr_model`, `recognize_text` (`src/recognition/model.py`).
  - Codec fallback and `is_ffmpeg_available` in `gui/utils/pipeline_wrapper.py` (lines ~31 and ~228-260, ~335): copy into `server/` with the Streamlit imports removed.
  - `export_json` / `export_csv` in `scripts/process_video.py`: they currently swallow exceptions, so extract and make the server path raise.
  - `docs/superpowers/prototypes/web-ui/` (static HTML prototype): visual reference only.
- **Constraints:**
  - Import `torch` before `paddle` (Windows DLL order).
  - `ALPRPipeline.__init__` validates the config *file*, so per-job settings are applied to an in-memory deep copy of `pipeline.config`, never by reloading.
  - Device is read from `detection.device` and `recognition.use_gpu`.
  - `scripts/` stays importable from `src/pipeline`.
  - No new `try/except ImportError` around mandatory deps.
  - Python 3.12, 100-char lines, Google docstrings, Conventional Commits.
  - Pin exact frontend versions (Node 22, npm).
- **Patterns:**
  - Tests are pytest under `tests/unit` and `tests/integration`.
  - Mock only model loading and OCR boundaries; use a scripted fake pipeline for server tests.
  - Server tests live in `tests/server/` and must run without GPU, weights or video.
- **Anti-goals:**
  - Do not expose or wire the ignored config keys.
  - Do not change OCR or track-state behavior.
  - Do not touch `gui/` or `streamlit` deps until T17.
  - Do not edit `docs/report/`.
  - `AGENTS.md` says do not scaffold `web/` or `server/` until the spec is approved; **confirm approval before T4/F1** (the spec is marked "Revised following design review").

## File map

### Goal: backend (`server/`, shared libs)

| Path | Create/Modify | Responsibility | Public surface | Status |
|---|---|---|---|---|
| `src/pipeline/alpr_pipeline.py` | modify | `reset()` also resets ByteTrack state; T4 adds an opt-in pre-load device override and stores the OCR-selected device | `ALPRPipeline.reset()`, `ALPRPipeline(config_path, *, device_override=None)` | verified |
| `src/recognition/model.py` | modify | T4 adds an opt-in return of the device selected by the existing OCR loader | `load_ocr_model(config, *, return_device=False)` | provisional |
| `src/pipeline/exports.py` | create | Shared detailed JSON/CSV export (CLI schemas); raising variants | `export_json`, `export_csv` (raise on failure) | provisional |
| `scripts/process_video.py` | modify | Call shared exports and keep CLI log-and-continue behavior | unchanged CLI | verified |
| `server/__main__.py`, `server/app.py` | create | Argument parsing (`--device`, host/port), app factory, static mount | `python -m server`, `create_app(...)` | provisional |
| `server/models.py` | create | Load video pipeline, image detector and shared OCR; actual device report; inference lock | `ModelHost` | provisional |
| `server/results.py` | create | Per-track best-reading aggregation; summary JSON/CSV | `BestReadings`, `TrackSummary` | provisional |
| `server/encode.py` | create | Codec fallback, FFmpeg conversion, video integrity check and partial-file cleanup | `VideoEncoder`, `VideoEncoder.discard()`, `ffmpeg_available()` | provisional |
| `server/jobs/store.py` | create | Job folder layout, `job.json`, settings, retention, recovery scan | `JobStore` | provisional |
| `server/jobs/runner.py` | create | Per-job run: reset, frames, draw, encode, exports, cancel checks | `run_job(...)` | provisional |
| `server/jobs/manager.py` | create | FIFO worker thread, status transitions, cancel/finalize cutoff | `JobManager` | provisional |
| `server/events.py` | create | Event log (`events.ndjson`), incrementing ids, replay, SSE generator | `EventLog` | provisional |
| `server/routes/*.py` | create | `health`, `settings`, `jobs`, `downloads`, `images` routers | the §5.5 endpoints | provisional |
| `server/settings_schema.py` | create | Declared basic/advanced settings and ranges; validation; apply to config copy | `SETTINGS`, `apply_settings()` | provisional |
| `requirements.txt`, `pyproject.toml` | modify | Add `fastapi`, `uvicorn`, `sse-starlette`, `python-multipart`, `httpx` (tests) | deps | verified |
| `tests/server/` | create | Backend tests with a scripted fake pipeline | pytest | provisional |

### Goal: frontend (`web/`)

| Path | Create/Modify | Responsibility | Public surface | Status |
|---|---|---|---|---|
| `web/` scaffold | create | Vite, React, TS, Tailwind v4, shadcn/ui, Vitest, Router, TanStack Query | `npm run dev/build/test`, `VITE_MODE` | provisional |
| `server/app.py` | modify (F1) | SPA fallback: unmatched non-API, non-asset GETs return `index.html` | unchanged routes | provisional |
| `.gitignore` | modify (F1, D1) | Keep `web/` JSON config and `web/src/lib/` tracked despite `*.json` and `lib/` rules; D1 unignores `web/public/samples/*/summary.csv` and `web/public/samples/*/plates.csv` | ignore rules | provisional |
| `web/src/api/` | create | Typed client, SSE hook, shared types for jobs, summaries and settings | `useJob`, `useJobEvents`, `api` | provisional |
| `web/src/pages/` | create | NewJob, Job, History, Image, Demo | routes | provisional |
| `web/src/components/results/` | create | Shared results view (player, track table, downloads) | `<ResultsView source>` | provisional |
| `scripts/build_demo_samples.py` | create | Run chosen clips through the job runner, gate duration/size/browser playback, and copy output to `web/public/samples/` | CLI | provisional |
| `web/public/samples/` | create | Static completed samples and index (`index.json` list shape; `<id>/job.json` detail) | static | provisional |
| `web/vercel.json`, `web/.env.demo` | create (F7) | Vercel static demo: `npm run build:demo`, SPA rewrite that keeps `samples/` and `assets/` as real paths | deploy config | provisional |

### Blast radius

| Path | Why sensitive | Behavior that must stay intact |
|---|---|---|
| `src/pipeline/alpr_pipeline.py` | Core shared by CLI, GUI and tests | `reset()` still clears tracks and frame count; the first `process_frame` after construction is unaffected; construction without `device_override` keeps the YAML device and the existing one-argument OCR loader call; `tests/integration/test_pipeline_integration.py::test_pipeline_reset` passes |
| `src/recognition/model.py` | Shared OCR loader used by the pipeline, image path and tests | `load_ocr_model(config)` still returns only the model; the opt-in tuple is returned only after a successful constructor call |
| `scripts/process_video.py` | Public CLI | Same output files, schemas, rounding and log-on-export-failure behavior |
| `requirements.txt`, `pyproject.toml`, `uv.lock` | Locked environment; ByteTrack reset depends on the Ultralytics version | Existing installs keep working; `streamlit` stays until T17 |
| `gui/` | Legacy still live until the gate | Untouched until T17 |

## Workflow (for implementers)

1. **writing-plans** produced this file (type-1 decomposition).
2. Per subtask: Plan mode plus **planning-subtasks** when **Plan mode** is `high` (or `medium` with a real remaining unknown).
3. Implementation after approval: **test-driven-development** for `yes` and the testable slice of `partial`; follow **Verification** for `no`.
4. Equivalent internal changes: record in the changelog and continue. A subtask split or merge updates the ids, Consumes/Produces and Blocked by. Material changes: pause, confirm, then log.

## Subtasks

Dependency notation: `Blocked by: T1` means start after T1 is done.

### Slice 1 — Backend video jobs

**Exit:** With a scripted fake pipeline, `POST /api/jobs` → SSE `progress`/`plate`/`done` → `summary.csv`, `plates.json`, `plates.csv` and the video are downloadable. Cancel and restart recovery behave per spec §5.8. Real run: two sequential videos through the real pipeline produce independent track IDs (manual, GPU).

#### T1 — Pipeline reset clears ByteTrack state

- [x] **Do:** Make `ALPRPipeline.reset()` also reset the Ultralytics tracker so a second job starts with fresh IDs. Write the reset test first.
- **Consumes:** `ALPRPipeline.reset()`, `detection_model.track(..., persist=True)`.
- **Produces:** `reset()` guarantees fresh tracker IDs and a fresh frame count for the next video.
- **Acceptance:**
  - After tracking frames, `reset()` then tracking again yields IDs restarting from 1 and `frame_count == 0`.
  - Reset before any tracking (no predictor yet) does not raise.
  - A missing or changed internal tracker attribute raises a clear error or warning rather than silently leaving stale state. The chosen mechanism is verified against the *locked* Ultralytics version (`uv.lock`), not only the installed 8.3.232.
  - A fresh-checkout unit test needs no weights (fake model exposing the tracker shape).
- **Compatibility:** Existing `test_pipeline_reset` still passes; the CLI is unaffected.
- **Blocked by:** —
- **Plan mode:** high (internal, version-dependent API; spec §5.2 says not to assume replacing `model.predictor` is safe)
- **TDD suitable:** yes
- **Verification:** `python -m pytest tests/unit tests/integration/test_pipeline_integration.py -k reset`. Plus a GPU smoke check: two videos back to back, IDs restart.

#### T2 — Best-reading aggregation and summary outputs

- [x] **Do:** Pure module that ingests per-frame track observations and keeps, per track, the valid reading with the highest raw OCR confidence. It serializes `summary.json` and `summary.csv`.
- **Consumes:** `PlateTrack` fields (`id`, `text`, `ocr_confidence`), the frame index, and the sighting start.
- **Produces:** `BestReadings.observe(frame_idx, tracks) -> list[TrackSummary]` (returns the rows created or improved this frame, which become `plate` events); `.rows()`, `.to_json()`, `.to_csv()`. `TrackSummary` = `{track_id, text, confidence, first_frame, best_frame}`.
- **Acceptance:** Per spec §5.3 and §8:
  - Duplicate text across tracks stays as separate rows.
  - Empty or `None` text never creates a row or erases a reading.
  - A lower-confidence reading is ignored.
  - An exact tie keeps the earlier reading.
  - Raw scores that round identically still choose by the raw value.
  - Text, confidence and `best_frame` update together.
  - A track that expires keeps its row.
  - Zero recognized tracks gives an empty list, not an error.
  - The CSV matches the table row-for-row.
- **Blocked by:** —
- **Plan mode:** skip
- **TDD suitable:** yes
- **Verification:** `python -m pytest tests/server/test_results.py`

#### T3 — Shared export helpers

- [x] **Do:** Extract the detailed JSON/CSV export from `scripts/process_video.py` into a shared module with raising behavior for the server. Keep CLI behavior (log, don't raise) unchanged.
- **Consumes:** existing `export_json(results, path, stats)` / `export_csv(results, path)` schemas.
- **Produces:** `src/pipeline/exports.py` `export_json`/`export_csv` that raise on failure; the CLI wraps them with its existing logging.
- **Acceptance:**
  - Output for a fixed input is byte-identical to the old CLI output (header, `timestamp:.2f`; the 3-place rounding happens when frame results are built, not in the exports).
  - A failing write raises on the shared function.
  - The CLI still logs and continues.
- **Blocked by:** —
- **Plan mode:** skip
- **TDD suitable:** partial (a characterization test pins the old output *before* the move, then the move is a stay-green refactor; the new raising behavior is test-first)
- **Verification:** `python -m pytest tests/unit/test_exports.py tests/integration/test_batch_video_processing.py -k export`; the characterization golden fixture is the before/after byte check.

#### T4 — Server skeleton, models, devices, health and settings

- [x] **Do:** Create the FastAPI app and `python -m server --device cuda|cpu`. It loads the video pipeline, a separate image detector and the shared OCR once (failing fast if models are missing), and holds the inference lock. It serves `GET /api/health` and `GET /api/settings`, and serves the built `web/dist` when present. Add deps.
- **Consumes:** `ALPRPipeline`, `load_detection_model`, the OCR model from the pipeline, `configs/pipeline_config.yaml`.
- **Produces:**
  - `create_app(host: ModelHost | None)` (tests inject a fake host).
  - `ModelHost` with `.pipeline`, `.image_detector`, `.lock`, `.report_devices()`.
  - Declared `SETTINGS` and `apply_settings(config, user_settings) -> config_copy`, with validation and ranges.
- **Acceptance:**
  - `--device cpu` forces detection and OCR to CPU.
  - With `cuda`, an OCR CPU fallback is reported with a warning; the two devices are reported separately.
  - Health shows models, FFmpeg availability and the busy flag.
  - Settings list only keys verified as read by the code: the four basic keys plus `recognition.regex`, `tracking.ocr_confidence_threshold`, `tracking.max_age`, `preprocessing.enable_enhancement`, and the `preprocess_plate` keys.
  - Out-of-range values are rejected.
  - None of the ignored keys appear.
  - Missing weights fail startup with a clear error.
- **Blocked by:** T1 (the host should only be used after reset works); spec approval confirmed
- **Plan mode:** high (device reporting, OCR fallback detection, and which preprocessing keys `preprocess_plate` reads are unverified)
- **TDD suitable:** partial (settings validation, health shape and fake-host app are test-first; real device detection is verified manually)
- **TDD suitable reason:** Real device and model loading need hardware.
- **Verification:** `python -m pytest tests/server -k "health or settings"`; manual `python -m server --device cpu` and `GET /api/health`.

#### T5 — Video encoding with codec fallback

- [x] **Do:** Move the codec fallback and FFmpeg check from the GUI wrapper into `server/encode.py` without Streamlit. Add an integrity check on the output. FFmpeg libx264 is tried first; when FFmpeg is missing or conversion fails, fall back to the direct codecs avc1 → H264 → X264, then mp4v with a browser warning.
- **Consumes:** `gui/utils/pipeline_wrapper.py` logic (read-only; do not edit `gui/`).
- **Produces:** `VideoEncoder(path, fps, w, h)` with `.write(frame)`, `.finalize() -> EncodeResult(path|None, warnings)`, and `.discard()` for partial-file cleanup; `ffmpeg_available()`.
- **Acceptance:**
  - Without FFmpeg and with only mp4v, finalize returns a path plus a "may not play in browsers" warning.
  - With FFmpeg available, libx264 conversion is tried before any direct codec; a failed conversion falls back to a direct browser codec, and to mp4v only when none works.
  - Total failure or a corrupt file returns `path=None` plus a warning and no exception.
  - A valid H.264 file returns no warning.
- **Blocked by:** —
- **Plan mode:** medium (the named unknown is which encoders exist on the target Windows machine; FFmpeg was not on PATH in review)
- **TDD suitable:** partial (fallback decision logic with the codec probe injected is test-first; real encoders are verified manually)
- **TDD suitable reason:** Codec availability is environment-dependent.
- **Verification:** `python -m pytest tests/server/test_encode.py`; manual: encode a 2s clip and play it in a browser.

#### T6 — Job store, runner and manager

- [x] **Do:** Implement the job folder layout (§5.4), the FIFO single worker, the per-job runner, cancellation, the finalizing phase, input cleanup and restart recovery.
- **Consumes:** `ModelHost` (T4), `BestReadings` (T2), the shared exports (T3), `VideoEncoder` and its `discard()` cleanup (T5), `ALPRPipeline.reset()` (T1), `draw_tracks_on_frame`, `VideoReader`.
- **Produces:**
  - `JobStore` (create, load, list, delete, recover).
  - `JobManager.submit(file, settings) -> Job`, `.cancel(id)`, `.get(id)`.
  - Statuses `queued|running|done|failed|cancelled` with phases `processing|finalizing`.
  - `run_job` emits events through `EventLog` (T7).
- **Acceptance** (spec §5.4, §5.8, §8):
  - Jobs run in FIFO order, and each job starts with `reset()` and its own config copy.
  - Cancelling a queued job works.
  - Cancelling a running job stops at the next frame boundary and discards partial results, keeping only status and progress.
  - Cancel is rejected once finalizing starts, including a race.
  - A pipeline exception gives `failed` with a stored message, and the worker continues with the next job.
  - A missing or corrupt video gives `done` with a warning and the data kept.
  - A data export failure is surfaced rather than only logged.
  - The server's input copy is deleted when a job ends.
  - Restart marks `running` as `failed` and restores `queued` in order. A queued job with a missing input fails and the queue continues.
  - Zero recognized tracks is `done` with an empty summary.
  - Delete refuses queued or running jobs.
- **Blocked by:** T1, T2, T3, T4, T5, T7
- **Plan mode:** high (concurrency, cancel and finalize race, recovery, many cross-module contracts)
- **TDD suitable:** yes
- **Verification:** `python -m pytest tests/server -k "job or manager or recovery or cancel"`

#### T7 — Event log and SSE with replay

- [x] **Do:** Append-only `events.ndjson` with incrementing ids and an SSE generator (via `sse-starlette`) that replays from `Last-Event-ID` and then follows live events.
- **Consumes:** job folder path (T6 layout).
- **Produces:** `EventLog.append(type, data) -> id`, `.replay(after_id)`, `.stream(after_id)`; event types `progress|plate|log|done|error`.
- **Acceptance:**
  - Ids strictly increase.
  - A reconnect with `Last-Event-ID` receives only later events.
  - A finished job's stream replays and closes.
  - A cancelled job's stream and log expose status and progress only, with no `plate` rows, including after a restart (filter or never persist plate events for cancelled jobs).
- **Blocked by:** —
- **Plan mode:** medium (named unknown: how to make "cancelled shows no plates" hold when `plate` events were already appended; options are a tombstone or a rewrite on cancel)
- **TDD suitable:** yes
- **Verification:** `python -m pytest tests/server/test_events.py`

#### T8 — Job REST endpoints and downloads

- [x] **Do:** Add routes `POST/GET /api/jobs`, `GET/DELETE /api/jobs/{id}`, `POST .../cancel`, `.../events`, `.../video` (range), `summary.csv`, `plates.json`, `plates.csv`, with upload validation.
- **Consumes:** `JobManager`, `EventLog`, `JobStore`.
- **Produces:** the §5.5 HTTP contract and the JSON shapes consumed by the frontend and the static demo: `Job` (`id, status, phase, progress, settings, source_filename, video_info, warnings, error, summary, created_at`) and `TrackSummary`. `created_at` is an ISO-8601 UTC timestamp (added for F5).
- **Acceptance:**
  - Reject before queueing: unsupported extension, over 500 MB, or a file OpenCV cannot open (the server file is removed).
  - Client filenames are never used as paths.
  - History is newest first.
  - `Range` requests on video return 206 and the correct headers.
  - The video route is 404 or disabled when a job has no valid video.
  - Cancelled jobs expose no downloads or partial summary.
  - Downloads return the persisted files, and the summary CSV equals the table.
- **Blocked by:** T6, T7
- **Plan mode:** skip
- **TDD suitable:** yes
- **Verification:** `python -m pytest tests/server`. Slice exit: a scripted end-to-end test through `TestClient`.

### Slice 2 — Live frontend

**Exit:** In a browser against `python -m server`, upload a video, watch progress and recognized tracks update, see the finalizing phase, play the annotated video, click a row to seek, download all three exports, cancel a running job, and reopen the job from History.

#### F1 — Frontend scaffold and serving

- [x] **Do:** Scaffold `web/` (Vite, React, TS, Tailwind v4 via `@tailwindcss/vite`, shadcn/ui, Router, TanStack Query, Vitest, RTL) with exact pinned versions, a `VITE_MODE` switch, and a dev proxy to `:8000`. FastAPI serves `web/dist` with SPA fallback.
- **Consumes:** T4's static mount.
- **Produces:** the app shell and layout, the route table (live: New job, Job, History, Image; demo: Demo only), `npm run dev|build|test`.
- **Acceptance:** `npm run build` yields `dist/`; the server serves it at `/` and deep links (`/jobs/<id>`) load; the demo mode build routes only Demo; a placeholder test runs.
- **Blocked by:** T4 (and the T8 contract for the types)
- **Plan mode:** skip
- **TDD suitable:** partial (test-first for the SPA deep-link fallback and the live/demo route tables; scaffold and styling are verified by build and browser)
- **TDD suitable reason:** Deep-link fallback and mode routing are testable behavior; scaffold and styling are not.
- **Verification:** `cd web && npm ci && npm run build && npm test`; open `http://localhost:8000/`.

#### F2 — API client, types and SSE hook

- [x] **Do:** Typed REST client over the §5.5 endpoints, TanStack Query hooks, and a `useJobEvents(jobId)` hook that applies `progress`/`plate`/`log`/`done`/`error` events (rows keyed by track id; reconnect resumes via `Last-Event-ID`).
- **Consumes:** the T8 JSON shapes and event types.
- **Produces:** `api.*`, `useJob`, `useJobEvents` returning `{progress, phase, fps, rows, logs, status}`.
- **Acceptance** (mocked `EventSource`):
  - A `plate` event for an existing track id updates that row and does not append a duplicate.
  - Events arrive in order.
  - A reconnect does not duplicate rows.
  - `done`/`error` close the stream.
  - A cancelled job shows no rows.
- **Blocked by:** F1, T8
- **Plan mode:** skip
- **TDD suitable:** yes
- **Verification:** `cd web && npm test -- api`

#### F3 — New job and Job pages

- [x] **Do:** New job page (upload, 4 basic settings, an advanced section rendered from `GET /api/settings`, read-only detection/OCR devices and warnings, start). Job page (live progress, FPS, recognized-track list, log, a distinct finalizing state, cancel with a discard warning).
- **Consumes:** F2 hooks, `GET /api/health`, `GET /api/settings`.
- **Produces:** the `/` and `/jobs/:id` routes.
- **Acceptance:**
  - The advanced section renders only what the backend declares.
  - A client-side file-type and size check mirrors the server.
  - Server rejection errors are shown.
  - At 100% frames with the phase `finalizing`, downloads are not offered and cancel is disabled.
  - Cancel confirms that partial results are discarded.
  - A device fallback warning is visible.
  - On `done`, the page renders the results view (F4).
  - The Job header shows a status badge; a done or failed or cancelled job offers no Cancel; a done job shows stat cards (tracks, frames, video length) instead of the progress block.
  - New job shows a file card after a choice, accepts a dropped file, and the start helper says why Start is disabled.
- **Blocked by:** F2, F4 (for the done state; stub with a placeholder until then)
- **Plan mode:** medium (named unknown: component structure for the dynamic settings form)
- **TDD suitable:** partial (state logic, finalizing and cancel are test-first; layout and styling are checked manually)
- **TDD suitable reason:** Visual design is not a testable behavior.
- **Verification:** `cd web && npm test -- pages`; manual run in a browser.

#### F4 — Shared results view

- [x] **Do:** `<ResultsView>` taking either API data or static data: video player (when available), recognized-track table, click-to-seek to `best_frame`, summary CSV, detailed JSON and CSV, and video download, with warnings and disabled video actions when there is no valid video.
- **Consumes:** `Job` and `TrackSummary` shapes; a data-source adapter (`api` or `static`).
- **Produces:** `ResultsView`, `resultsSource` adapters (API, static path).
- **Acceptance:**
  - Seek time is `best_frame / fps`.
  - A job with no video shows the table plus a warning, and seeking and the video download are disabled.
  - An empty summary shows an empty state, not an error.
  - A cancelled job shows status only.
  - Identical rendering with API and static fixtures.
- **Blocked by:** F2
- **Plan mode:** skip
- **TDD suitable:** yes
- **Verification:** `cd web && npm test -- results`

#### F5 — History page

- [x] **Do:** List jobs (newest first) with submitted time, status and progress, open, and delete (confirm). Cancelled jobs show status and progress only.
- **Consumes:** `GET /api/jobs` (including `created_at`), `DELETE`.
- **Acceptance:** Delete is unavailable for queued or running jobs; deleting refreshes the list; the empty state renders; rows show the submitted time; failed list and delete errors are shown; the list refreshes while a job is active. Status uses the shared badge; Escape closes the delete dialog and focus returns to its trigger.
- **Blocked by:** F2
- **Plan mode:** skip
- **TDD suitable:** yes
- **Verification:** `cd web && npm test -- history`. Slice exit check as above (manual, with the real server).

### Slice 3 — Single-image detection

**Exit:** Video → image → video through the real server gives correct image detections and fresh tracking on the second video; the Image page shows the annotated result and recognized plates, and shows busy while a video is running.

#### T9 — Image endpoint and detector isolation

- [x] **Do:** `POST /api/images` using the dedicated detector (`detect_plates`) and the shared OCR (`recognize_text`), under the shared inference lock. It returns the plates and an annotated PNG, or a busy response if inference is occupied.
- **Consumes:** `ModelHost.image_detector`, `.lock`, `detect_plates` and `recognize_text` signatures (verify against `src/detection/model.py:179` and `src/recognition/model.py:112`).
- **Produces:** a `POST /api/images` response of `{plates: [{text, confidence, bbox}], annotated_png (base64 or URL)}`, or `409/503 busy` with a stable error code.
- **Acceptance:**
  - The non-blocking lock acquire returns busy while a video job is running, and this holds under a race with the worker.
  - A bad or oversize image returns a 4xx.
  - A zero-plate image is a success with an empty list.
  - Isolation (GPU, locked Ultralytics): after video A, an image request, then video B, the track IDs of B restart fresh and are unaffected by the image call.
- **Blocked by:** T4, T6, T1
- **Plan mode:** high (tracker-callback isolation is only provable against the locked Ultralytics)
- **TDD suitable:** partial (busy/lock/validation are test-first with fakes; isolation needs the real model)
- **TDD suitable reason:** Callback leakage can only be seen with the real tracker.
- **Verification:** `python -m pytest tests/server -k image`; GPU smoke for isolation.

#### F6 — Image page

- [x] **Do:** Upload one image, show the annotated result and plate list. On busy, show a message and keep the selected file for retry.
- **Consumes:** `POST /api/images`.
- **Acceptance:** The busy response keeps the selection and offers retry; an error is shown; an empty result is a message.
- **Blocked by:** T9, F1
- **Plan mode:** skip
- **TDD suitable:** yes
- **Verification:** `cd web && npm test -- image`

### Slice 4 — Static demo

**Exit:** `VITE_MODE=demo npm run build` opened through any static server (no backend) lets a visitor pick either sample and use the player, seek, and all downloads, labeled **Preprocessed**.

#### D1 — Sample generation script

- [x] **Do:** `scripts/build_demo_samples.py` runs chosen clips through the same job runner (T6) and copies `job.json`, `summary.json`, `summary.csv`, `plates.json`, `plates.csv`, the annotated video and `index.json` into `web/public/samples/` (`index.json` at the root lists the public `Job` shape day-then-night with `summary: null`, and each `<id>/job.json` is the public detail snapshot). It verifies playback and seeking in a local headless Chrome or Edge and fails closed when a browser is unavailable or the probe fails. Update `.gitignore` to unignore only the sample CSVs.
- **Consumes:** `JobManager`/`run_job` (T6), `public_job`, `video_is_valid`, `BROWSER_WARNING`.
- **Produces:** the sample index (the same `Job` shape as the API list) plus the sample files.
- **Acceptance:**
  - The script fails if a sample exceeds 15 s or 10 MB total.
  - The script fails if the video is not browser-playable (validated with a real local headless browser; no FFmpeg/ffprobe on PATH required).
  - The script produces static data that `ResultsView` consumes unchanged.
  - The static summary equals the live summary for the same job.
- **Blocked by:** T6
- **Plan mode:** medium (named unknown: clip choice, public-distribution suitability and recognition quality need the user's review)
- **TDD suitable:** partial (the cap checks and the index builder are test-first; clip selection is a manual review)
- **TDD suitable reason:** Footage selection is a human decision.
- **Verification:** `python -m pytest tests/server -k samples`; manual review of the two clips.

#### F7 — Demo page and demo build

- [x] **Do:** Demo page (choose a sample, show its results immediately, label **Preprocessed**, load only the selected sample) with a demo build and a Vercel deploy configuration (`web/vercel.json`, Root Directory `web`).
- **Consumes:** F4 static adapter, D1 output.
- **Acceptance:**
  - Only the selected sample is fetched.
  - There is no processing UI in demo mode.
  - The build works under a sub-path base URL.
  - All downloads work from static paths.
- **Blocked by:** F4, D1
- **Plan mode:** skip
- **TDD suitable:** partial (sample selection and fetch behavior are test-first; Vercel config is verified manually)
- **TDD suitable reason:** Deployment config is declarative.
- **Verification:** `cd web && VITE_MODE=demo npm run build && npx vite preview`; manual check with the server stopped.

### Slice 5 — Acceptance gate and legacy removal

**Exit:** The gate (spec §7) passes and is recorded, `gui/` is gone, and docs match the new launch commands.

#### T16 — Acceptance suite and Windows GPU smoke test

- [x] **Do:** Close the test gaps from spec §8 (anything not covered per task) and run the manual or slow-marked GPU smoke test.
- **Consumes:** everything above.
- **Acceptance** (recorded in the changelog or a short results note):
  - Two videos with an image request between them, with tracker isolation shown.
  - Actual device reporting.
  - Browser playback, seeking and downloads.
  - Restart recovery.
  - The static demo.
  - Backend and frontend suites green; `python -m pytest tests/unit` still green.
- **Blocked by:** T8, T9, F3, F4, F5, F6, F7
- **Plan mode:** medium (named unknown: the exact smoke checklist and a `@pytest.mark.slow` layout)
- **TDD suitable:** partial (gap tests are test-first; the smoke test is manual)
- **TDD suitable reason:** Needs real hardware and a browser.
- **Verification:** `python -m pytest tests/server tests/unit && cd web && npm test`; manual checklist.

#### T17 — Remove Streamlit/Electron and update docs

- [x] **Do:** Only after T16 passes and the user agrees: delete `gui/`, drop `streamlit` from `pyproject.toml` and `requirements.txt` (refresh `uv.lock`), update `README.md`, `docs/user_guide.md`, `docs/troubleshooting.md` and `AGENTS.md` (launch commands, layout, remove the in-flight section and the now-wrong `gui/` references). Leave `docs/report/` unchanged.
- **Acceptance:**
  - No remaining imports of `gui` or `streamlit`.
  - `python -m pytest tests/unit` passes.
  - The docs name the new commands (`python -m server --device cuda`, `npm run build`).
  - `docs/report/` has no diff.
- **Blocked by:** T16
- **Plan mode:** skip
- **TDD suitable:** no (deletion and docs)
- **TDD suitable reason:** No behavior added; the remaining suite is the guard.
- **Verification:** `rg "streamlit|from gui|import gui"`; `python -m pytest tests/unit`; `git diff --stat -- docs/report` is empty.

## TDD note (implementation)

Per subtask, obey **`TDD suitable`**: `yes` is strict test-driven-development; `partial` applies it only to the testable slice; `no` follows **Verification**. T1 starts with the reset test (spec §5.2). Mock only true external boundaries (model loading, OCR, codec probes); use the scripted fake pipeline for server tests. State which tests actually ran and which needed GPU, weights or video.

## Plan changelog

| Date | Change | Kind |
|---|---|---|
| 2026-12-12 | Initial plan from the revised spec | — |
| 2026-12-12 | T3 verification names `tests/unit/test_exports.py`; rounding happens when frame results are built, not in the exports | equivalent |
| 2026-12-13 | T4 adds opt-in pipeline device override and OCR device result; T4 supplies the FFmpeg probe reused by T5 | material (agreed) |
| 2026-12-13 | T5 adds VideoEncoder.discard() for cancellation; T5 probes codecs at construction and adjusts FFmpeg flags (4:2:0, even size, faststart, no audio) | material (agreed) |
| 2026-12-13 | T6 includes the agreed caught-up T7 cancellation cursor fix; no API or dependency change | equivalent (agreed) |
| 2026-12-14 | T8 shares the queued job event log through worker claim so cancellation is observed; no API, wire format or dependency change | equivalent (agreed) |
| 2026-12-16 | F1 is TDD partial (SPA fallback, mode routes); adds `server/app.py` SPA fallback and `.gitignore` exceptions to its files | material (agreed) |
| 2026-12-17 | F5 adds `created_at` to the public `Job` shape (T8) so History can show Submitted; Duration, Tracks and Rerun are dropped | material (agreed) |
| 2026-12-18 | Visual alignment with the OpenDesign prototype: F1 shell layout (900px breakpoint), F3 Job and New job states, F5 status badges, header New job link and Escape-to-close delete dialog; no interface or API change | equivalent (agreed) |
| 2026-12-22 | D1 uses local headless Chrome/Edge to verify playback and seeking, API list/detail metadata and sample-only CSV exceptions | material (agreed) |
| 2026-12-23 | F7 deploys the static demo on Vercel instead of GitHub Pages; no GitHub Actions workflow | material (agreed) |
| 2026-12-23 | T16 adds `tests/smoke/` (slow-marked real-GPU smoke: devices, video → image → video isolation, live SSE, exports, browser playback, restart recovery) and records the gate in `docs/superpowers/notes/2026-12-23-t16-acceptance-results.md`; no production change | equivalent (agreed) |
| 2026-12-23 | T17 deletes `gui/` and drops `streamlit` (`uv.lock` loses only the Streamlit tree); also updates `docs/developer_guide.md` and `docs/project_structure.md`, which described the GUI in detail; `docs/report/` untouched | material (agreed) |
| 2026-12-23 | T5 prefers FFmpeg libx264 over direct OpenCV codecs (about 5 Mbps versus about 58 Mbps, which breaks the 10 MB sample cap); when FFmpeg is missing or conversion fails, it falls back to avc1/H264/X264 and then mp4v with a warning; no API or dependency change | material (agreed) |
| 2026-12-24 | `imageio-ffmpeg` added to the web server dependencies, reversing the T5 "no dependency change" note; without it a 7 s clip came out at 50.7 MB | material (agreed) |
