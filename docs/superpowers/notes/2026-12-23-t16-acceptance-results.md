# T16 acceptance gate results

**Date:** 2026-12-23
**Task:** T16 — Acceptance suite and Windows GPU smoke test (`docs/superpowers/plans/2026-12-11-web-ui-plan.md`)
**Spec:** §7 (legacy removal gate), §8 (testing), §10 (remaining verification)

Result: **the gate passes**. Automated backend and frontend suites are green, the real-GPU
smoke passes in the locked environment, and the browser pass over the live app and the
static demo is recorded below. No item of the gate is failed; three observations are listed
at the end for later follow-up, none blocking.

## Environment

| Item | Value |
|---|---|
| Interpreter | `F:\Felix_stuff\ALPR_GTA5\.venv\Scripts\python.exe` (Python 3.12.9) |
| Ultralytics | 8.3.207 (the version in `uv.lock`; the PATH `python` has 8.3.232) |
| Torch | 2.8.0+cu126, CUDA available, NVIDIA GeForce RTX 3070 Ti |
| OCR | paddlepaddle 3.2.2 CPU, paddleocr 3.8.0 |
| Server | fastapi 0.128.0, uvicorn 0.40.0, sse-starlette 2.2.1 |
| OpenCV | 4.11.0 |
| FFmpeg on PATH | not available (`ffmpeg_available: false`) |
| Browser | Chrome and Edge installed; used by the headless playback probe |
| Node / npm | 22.19.0 / 10.9.3 |

The server log confirms the device placement: `Target device: cuda` for detection, and
PaddleOCR's `CUDA not available, falling back to CPU` → `PaddleOCR model loaded successfully
on cpu`. Videos encoded without FFmpeg through OpenCV's codecs; no browser-compatibility
warning was produced and the outputs played in headless Chrome/Edge.

`GET /api/health` with the real models (temporary jobs root):

```json
{"status": "ok", "models": {"video_detector": true, "image_detector": true, "ocr": true},
 "devices": {"detection": "cuda", "ocr": "cpu"},
 "warnings": ["OCR fell back to CPU; detection is using CUDA."],
 "ffmpeg_available": false, "busy": false}
```

## Commands run

```bash
.venv/Scripts/python.exe -m pytest tests/smoke -m slow -q      # 5 passed in 206.74 s (0:03:26)
.venv/Scripts/python.exe -m pytest tests/smoke -q              # 5 skipped (marker deselected; nothing launched)
.venv/Scripts/python.exe -m pytest tests/server tests/unit -q  # 362 passed
cd web && npm test                                             # 22 files, 175 tests passed
cd web && npm run build:demo && npx vite preview               # static demo pass
cd web && npm run build && .venv/Scripts/python.exe -m server --device cuda   # live pass
```

## New smoke module

`tests/smoke/` (new, test-only; no production code changed):

- `conftest.py` — registers the `slow` marker, skips the tests unless `-m slow` is given,
  resolves the clips (`ALPR_SMOKE_DAY`, `ALPR_SMOKE_NIGHT`, `ALPR_SMOKE_LONG`,
  `ALPR_SMOKE_DEVICE`), and starts real server processes via `create_app(jobs_root=<temp>)`.
- `harness.py` — child-process lifecycle, health/job polling, SSE parsing, frame extraction.
- `test_gpu_smoke.py` — five tests (below).

Nothing is written to `outputs/jobs` or `web/public`; inputs, outputs and server logs live in
pytest's temp directory.

## Smoke test results (real models, locked `.venv`)

Inputs: day = `outputs/test_videos/day-clear_test_video_1.mp4` (208 frames),
night = `outputs/demo_review/night_rain_del-perro_02_42-48.mp4` (180 frames),
long = `outputs/test_videos/night-rain_test_video_1.mp4` (2455 frames).

| Test | Result | Evidence |
|---|---|---|
| `test_health_reports_actual_devices` | PASS | JSON above: detection `cuda`, OCR `cpu` reported separately with the fallback warning, all three models loaded, `ffmpeg_available: false` |
| `test_video_image_video_keeps_tracker_isolated` | PASS | Video A: 3 tracks, IDs 1, 17, 28 (`46AQV201`, `87WJS141`, `89EOI572`). Image at A's best frame (frame 60): 200, a plate with text including `46AQV201`, annotated PNG 1080×1920. During video B: image request → 409 `inference_busy`. Video B: 6 tracks, IDs **1, 5, 92, 98, 112, 119** — restarted at 1 after the image request. Live SSE: IDs strictly increasing from 1, last event `done`, progress reached 180/180 with a `finalizing` progress event, latest `plate` per track equals the final summary |
| `test_exports_match_the_summary` | PASS | `summary.csv` equals the table row-for-row; `plates.json` has `{statistics, frames}` with frame records; `plates.csv` header equals the CLI header; no `input.*` left in either job folder |
| `test_annotated_video_plays_and_seeks_in_a_browser` | PASS | Full video bytes equal the file; `Range: bytes=0-99` → 206 with `Content-Range: bytes 0-99/<size>`; headless Chrome/Edge probe: duration 6.0 s, midpoint seek 3.0 → 3.0 |
| `test_restart_recovery_after_hard_kill` | PASS | Killed the server while job 1 (long clip) was running with ≥ 1 processed frame. After restart: job 1 `failed` with `Server restarted while this job was running.`, no input copy, no `annotated*` file; job 2 (queued) ran to `done` with 3 tracks starting at ID 1 and its input removed; `DELETE` job 1 → 204 and folder gone |

Video B's IDs match the published static night sample (`1, 5, 92, 98, 112, 119`, all
`85TSV030`), and the restored day job's IDs match the published day sample and the smoke
day run (`1, 17, 28`). The tracker reset therefore holds across a real video → image →
video sequence and across a restart on the locked Ultralytics version.

## Browser pass (built live UI and static demo)

The live app was driven in a real browser against `.venv/Scripts/python.exe -m server
--device cuda` serving the rebuilt `web/dist`. The static demo was driven against
`npx vite preview` with the server stopped.

### Static demo (server stopped)

| Check | Result | Evidence |
|---|---|---|
| Heading, **Preprocessed** label, two samples | PASS | `Demo · sample results`, `Preprocessed`, radio `Clear day 6.9 s` and `Rainy night 6.0 s` |
| Only the selected sample is fetched | PASS | Initial load fetched `samples/index.json` and only the day sample's `job.json`; switching to Rainy night fetched only `22f3741a-…/job.json` |
| Chosen results render | PASS | Day: 3 tracks (`46AQV201`, `87WJS141`, `89EOI572`) with duplicate-text notes; night: 6 tracks of `85TSV030` with cross-track notes |
| Click-to-seek wiring | PASS (seek assignment) | Selecting row `#17` set `aria-current="true"` and `video.currentTime = 4.0` (frame 120 / 30 fps); actual decoding is covered by the headless probe below (see Observation 1) |
| Downloads from static paths | PASS | Menu links are `/samples/<id>/…`; all four return 200 (`summary.csv` 165 B, `plates.json` 82 816 B, `plates.csv` 11 394 B, `annotated.mp4` 4 348 843 B); the downloaded `summary.csv` is identical to the repo sample |
| No processing UI, no `/api` requests | PASS | No `/api` requests in the network log; no processing controls on the page |
| Sub-path base URL | PASS | `VITE_BASE=/alpr-demo/ npm run build:demo` + preview with the same base: page, assets and `samples/index.json` load under `/alpr-demo/` |

After the demo pass, `npm run build` was run again so `web/dist` holds the live build.

### Live app (real server, real models)

| Check | Result | Evidence |
|---|---|---|
| New job: devices and warnings | PASS | `Server devices — Detection: cuda / OCR: cpu` and `OCR fell back to CPU; detection is using CUDA.`, read-only |
| New job: settings the backend declares | PASS | Four basic controls plus Advanced with plate regex, OCR confidence threshold, track max age and the `preprocessing.*` keys |
| New job: file card and Start | PASS | Choosing the night clip showed the file card; `Start job` enabled; helper `Your video stays on this machine.` |
| Job page: live progress, rows, log | PASS | `Running`, `21.7% 39/180 frames 3.3 fps`, rows `#1 85TSV030 99.9%`, `#5 85TSV030 99.9%`, log `Processing video.` — updated over SSE |
| Job page: finalizing state | Not caught live | The finalizing window was under the sampling interval for 180–208-frame clips; covered by `web/src/pages/job-page.test.tsx` and by the smoke SSE `finalizing` assertion (Observation 2) |
| Done: stat cards + results view | PASS | Job `705be6c5-…`: `Tracks recognized 6`, `Frames processed 180`, `Video length 00:06`; 6 rows matching `summary.csv` |
| Row click seeks | PASS (seek assignment) | Selecting `#92` set `aria-current` and `video.currentTime = 3.6` (frame 108 / 30 fps) |
| Downloads | PASS | Menu links point at `GET /api/jobs/<id>/{summary.csv,plates.json,plates.csv,video}`; all return 200, `video` with range → 206; `summary.csv` matches the table; both live outputs play and seek in headless Chrome/Edge (night: 6.0 s, seek 3.0 → 3.0; day: 6.93 s, seek 3.467 → 3.467) |
| History | PASS | Newest first; the new job first with `Submitted 2026-12-23 09:22 UTC`, `Done`, Open/Delete; `Open` reopens the job with the same 6 rows |
| Cancel a running job | PASS | Long clip (2455 frames) at `4.2% 104/2455 frames`: `Cancel job` → dialog `Partial results will be discarded. The tracks recognized so far can't be recovered.` → `Discard and cancel` → badge `Cancelled`, `4.3% 105/2455 frames`, no rows, no video, no downloads, no Cancel button. API: `summary: null`, all downloads 404; job folder holds only `job.json` and `events.ndjson` |
| Image page: busy and retry | PASS | While the video job ran: chosen image → `Models are busy — Your image is still selected. Try again shortly.`, Retry only, `Not analyzed: models busy`. After the video was cancelled: Retry → `Recognizing plates…` → annotated image and `Recognized plates 1 — 28FJN643 100.0%` |
| Deep link | PASS | Opening `/jobs/00ae7c07-…` directly in a new tab rendered the job page |

### Jobs created in `outputs/jobs` during the live pass (left in place)

- `705be6c5-d9e3-4116-ab64-c6f9dd4e575b` — `night_rain_del-perro_02_42-48.mp4`, done
- `1115c121-5a92-43c0-92ad-1f217b8977e2` — `day-clear_test_video_1.mp4`, done
- `00ae7c07-b573-45c3-9260-3187bd563fa7` — `night-rain_test_video_1.mp4`, cancelled

The 8 older job folders in `outputs/jobs` predate this pass and were not touched.

## Observations (not blocking, not fixed here)

1. **Media playback in the connected browser tab.** The browser used for the pass would not
   start loading any `<video>` (the app's element and a fresh element both stayed at
   `readyState 0`, `networkState 2`, no error), while an in-page `fetch` of the same URL
   returned 206. In-page playback and seeking were therefore verified with the headless
   Chrome/Edge probe (`verify_browser_playback`): on the smoke outputs, both live-server
   outputs and, in D1, the published samples. Row-click seeking was observed through
   `video.currentTime` and `aria-current` in the DOM. It is worth one manual play in the
   user's normal browser if a human eye is wanted on the player.
2. **Finalizing UI state not captured live.** For 180–208-frame clips the finalizing window
   is under a second on this machine. The state is covered by the frontend tests and the
   server-side `finalizing` progress event in the smoke test.
3. **Raw keys as labels in Advanced settings.** Several preprocessing settings show their
   raw key as the label (for example `preprocessing.enable_enhancement`,
   `preprocessing.use_clahe`) because `web/src/pages/new-job/setting-labels.ts` has human
   labels only for some keys. Cosmetic; the values and ranges come from the backend.

Browser-tool notes: the extension cannot attach local files to `<input type=file>`, so clips
and images were placed in the real file input as `File` objects fetched over a loopback
server, which exercises the same change handler, validation and upload path; clicks that the
tool could not deliver were issued as DOM clicks on the same controls.

## Follow-up: playback inside the built apps (2026-12-23, later the same day)

Observation 1 is closed. Playback and row-click seeking were re-checked inside the built
pages themselves, driven by a throwaway Node script over the Chrome DevTools protocol
(headless `chrome.exe --headless=new --disable-gpu`, autoplay allowed). No repository code
was changed for this check.

| App | Setup | Result |
|---|---|---|
| Static demo | `npm run build:demo`, `vite preview` at `http://localhost:4173`, ALPR server stopped | Clear day and Rainy night both loaded and played |
| Live job | `npm run build`, `.venv/Scripts/python.exe -m server --device cuda`, existing finished job `705be6c5-…` | Loaded and played |

In each app the video element reached `readyState 4` with a decoded picture
(`videoWidth 1920`), played from 0 s to about 0.8 s, and a click on a track row fired
`seeked` at that row's best frame with `aria-current="true"` on the row and playback
resuming from the new position:

- Demo, Clear day: 6.93 s; row `#17 87WJS141` → 4.0 s (frame 120).
- Demo, Rainy night: 6.0 s; row `#5 85TSV030` → 0.2 s (frame 6), then played on to 0.8 s.
- Live job `705be6c5-…`: 6.0 s, 6 tracks; row `#5 85TSV030` → 0.2 s (frame 6), then played
  on to 0.8 s.

Screenshots of each state showed the annotated frame with the plate at the selected row's
reading. `web/dist` was left holding the live build.
