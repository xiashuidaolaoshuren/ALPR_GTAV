<div align="center">

# GTA V ALPR

**Automatic License Plate Recognition for GTA V gameplay footage — powered by YOLOv8, ByteTrack, PaddleOCR, FastAPI, and React.**

[![Python](https://img.shields.io/badge/Python-3.12%E2%80%933.13-3776AB?logo=python&logoColor=white)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-CUDA%2012.6%20%7C%20CPU-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Ultralytics YOLOv8](https://img.shields.io/badge/Detection-YOLOv8n-00FFFF)](https://github.com/ultralytics/ultralytics)
[![PaddleOCR](https://img.shields.io/badge/OCR-PaddleOCR%203.8-2932E1)](https://github.com/PaddlePaddle/PaddleOCR)
[![FastAPI](https://img.shields.io/badge/Backend-FastAPI%200.128-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![React](https://img.shields.io/badge/Frontend-React%2019%20%2B%20TypeScript-61DAFB?logo=react&logoColor=black)](https://react.dev/)

[About](#about-the-project) · [Architecture](#architecture) · [Getting Started](#getting-started) · [Usage](#usage) · [Benchmarks](#evaluation--benchmarks) · [Development](#development--testing) · [Documentation](#documentation)

</div>

---

## Table of Contents

- [About the Project](#about-the-project)
- [Architecture](#architecture)
- [Tech Stack](#tech-stack)
- [Getting Started](#getting-started)
- [Usage](#usage)
- [Evaluation & Benchmarks](#evaluation--benchmarks)
- [Project Structure](#project-structure)
- [Development & Testing](#development--testing)
- [Troubleshooting](#troubleshooting)
- [Documentation](#documentation)
- [Acknowledgments](#acknowledgments)
- [Disclaimer](#disclaimer)

---

## About the Project

**GTA V ALPR** is an end-to-end computer vision system (originally built for AIST4010) that detects, tracks, and reads license plates in Grand Theft Auto V gameplay videos and screenshots across day, night, clear, and rainy conditions.

Every video frame passes through a three-stage pipeline orchestrated by `ALPRPipeline`:

1. **Detect + Track** — A fine-tuned YOLOv8n detector runs with Ultralytics ByteTrack (`persist=True`) to localize plates and maintain track IDs across frames.
2. **Track State Management** — `PlateTrack` tracks lifecycle, active/lost status, and OCR scheduling so stable plates are not re-read on every frame.
3. **Recognize + Post-process** — PaddleOCR 3.x reads cropped plates, applies look-alike character correction, validates against the GTA V format (`^\d{2}[A-Z]{3}\d{3}$`), and retries once on a CLAHE/sharpened crop if the initial read fails.

### Key Features

- **Refactored Web UI (`server/` + `web/`)** — Upload videos, configure pipeline settings, watch live Server-Sent Events (SSE) progress and plate detections, play back browser-ready H.264 annotated MP4s, click any plate row to seek to its best frame, and browse persisted job history.
- **Static Demo Build** — Build a serverless frontend (`npm run build:demo`) bundled with preprocessed clear-day and rainy-night sample clips for static hosting (e.g., Vercel via `web/vercel.json`).
- **Single-Image Inspection** — Test plate detection and OCR on individual PNG, JPEG, or WebP screenshots directly from the Web UI or CLI.
- **Multi-Object Tracking** — ByteTrack association avoids redundant OCR calls and aggregates the highest-confidence reading per vehicle track.
- **Adaptive Preprocessing** — Automatic upscaling, CLAHE local contrast enhancement, optional Gaussian blur, and brightness-preserving sharpening improve readability in rain and low light.
- **Structured Exports & CLI Automation** — Export summary CSV/JSON, detailed per-frame JSON/CSV, and H.264 MP4 video from the Web UI or batch scripts.

---

## Architecture

```mermaid
flowchart LR
    Web["Web UI (React 19 + Vite)"] -->|REST & SSE| API["FastAPI Server (server/)"]
    CLI["CLI (scripts/process_video.py)"] --> Pipeline
    API --> Queue["FIFO Job Manager & outputs/jobs/"]
    Queue --> Pipeline["ALPRPipeline (src/pipeline/)"]
    Pipeline --> Detect["1. YOLOv8n + ByteTrack"]
    Detect --> Track["2. PlateTrack State"]
    Track --> OCR["3. PaddleOCR 3.x + Regex/Retry"]
    OCR --> Out["Outputs: H.264 MP4, CSV, JSON"]
```

For a detailed interactive breakdown of modules, routes, and data flow, open [docs/architecture/system-architecture.html](docs/architecture/system-architecture.html) in a browser or read the [Web UI Architecture](docs/developer_guide.md#web-ui-architecture) section of the Developer Guide.

---

## Tech Stack

| Layer | Technologies |
|-------|-------------|
| **Core ML & CV** | Python 3.12–3.13, PyTorch (CUDA 12.6 / CPU), Ultralytics YOLOv8 + ByteTrack (`lap`), PaddleOCR 3.8.0 (`paddlepaddle==3.2.2`), OpenCV, Albumentations |
| **Backend (`server/`)** | FastAPI 0.128, Uvicorn, `sse-starlette`, `imageio-ffmpeg` (bundled `libx264` MP4 encoding), PyYAML |
| **Frontend (`web/`)** | React 19, TypeScript, Vite 8, Tailwind CSS v4, shadcn/ui + Radix UI, React Router 7, TanStack Query |
| **Testing & Tooling** | Pytest, `httpx`, Vitest, React Testing Library, `uv` |

---

## Getting Started

### Prerequisites

- **Python**: `3.12` or `3.13` (`pyproject.toml` requires `>=3.12,<3.14`)
- **Node.js**: `>=22.13.0` (only needed to build or develop the Web UI)
- **Hardware**: NVIDIA GPU with CUDA 12.6 recommended for real-time detection (CPU-only mode is supported via `--device cpu`)
- **Weights**: The fine-tuned YOLOv8n detector (`models/detection/yolov8_finetuned_v2_best.pt`) is included in the repository; PaddleOCR models download automatically on first OCR run

### 1. Clone and Install Python Dependencies

```powershell
git clone https://github.com/xiashuidaolaoshuren/ALPR_GTAV.git
cd ALPR_GTAV
```

**Option A — `uv` (recommended on Windows, uses `pyproject.toml` + `uv.lock` with CUDA 12.6 wheels):**

```powershell
uv sync
.venv\Scripts\Activate.ps1
```

**Option B — `venv` + `pip`:**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1

# GPU (CUDA 12.6) — or use https://download.pytorch.org/whl/cpu for CPU-only
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
```

> [!NOTE]
> **Windows OCR runtime:** OCR runs on CPU with `paddlepaddle==3.2.2` + `paddleocr==3.8.0`. On Windows, Paddle 3.x GPU wheels conflict with PyTorch's bundled cuDNN 9 DLLs in the same process (`WinError 127`), and Paddle 3.3 CPU has a oneDNN PIR regression. Keeping `recognition.use_gpu: true` safely falls back to CPU with a warning banner in the Web UI.

### 2. Verify Your Environment

```powershell
python scripts/diagnostics/verify_gpu.py
```

This checks PyTorch CUDA availability, PaddlePaddle runtime status, core package imports, and installed versions.

### 3. Build and Run the Web UI

Build the live React bundle once into `web/dist`, then launch the FastAPI server (models load on startup):

```powershell
cd web
npm ci
npm run build
cd ..

python -m server --device cuda
```

Open `http://127.0.0.1:8000` in your browser. Pass `--device cpu`, `--host`, or `--port` as needed:

```powershell
python -m server --device cpu --host 127.0.0.1 --port 8000
```

### 4. Static Demo Build (No Server Required)

To preview or deploy the standalone demo with two preprocessed samples (`clear-day.mp4` and `rainy-night.mp4`):

```powershell
cd web
npm run build:demo
npm run preview
```

`web/vercel.json` is preconfigured to deploy this static demo directly on Vercel. Because both `npm run build` and `npm run build:demo` output to `web/dist`, run `npm run build` again before restarting `python -m server` for live local processing.

---

## Usage

### Web UI

The live Web UI provides four views with a responsive sidebar and light/dark theme toggle:

| Route | Purpose |
|-------|---------|
| **New job** (`/`) | Upload an MP4, AVI, MOV, or MKV video (up to 500 MB), tweak basic/advanced pipeline settings, and submit a job to the FIFO queue. |
| **Job detail** (`/jobs/:id`) | Watch live frame progress, FPS, recognized plates, and logs over resumable SSE (`Last-Event-ID`). Cancel anytime to discard partial artifacts. Once complete, play the H.264 annotated MP4, click any plate row to seek to its best frame, and download exports. |
| **History** (`/history`) | Reopen completed, failed, or cancelled jobs persisted under `outputs/jobs/`. |
| **Image** (`/image`) | Upload a single PNG, JPEG, or WebP image (up to 20 MB / 16 MP) for immediate detection and OCR. Returns `409` while a video job holds the inference lock. |

### Command-Line Interface

**Process a single video:**

```powershell
python scripts/process_video.py `
  --input "path/to/video.mp4" `
  --output "outputs/annotated_video.mp4" `
  --config "configs/pipeline_config.yaml"
```

**Fast metadata-only run (skip video rendering, export JSON + CSV):**

```powershell
python scripts/process_video.py `
  --input "path/to/video.mp4" `
  --no-video `
  --sample-rate 5 `
  --export-json "outputs/results.json" `
  --export-csv "outputs/results.csv"
```

**Run single-image plate detection:**

```powershell
python scripts/inference/detect_image.py `
  --image "path/to/image.jpg" `
  --output "outputs/detection_result.jpg" `
  --con 0.25 `
  --device cuda
```

**Batch frame extraction from `outputs/raw_footage/<condition>/`:**

```powershell
python scripts/data_ingestion/batch_process_footage.py --fps 5 --quality 95
```

**Validate a YAML configuration file:**

```powershell
python scripts/utils/validate_config.py configs/pipeline_config.yaml
```

### Configuration

All defaults live in [configs/pipeline_config.yaml](configs/pipeline_config.yaml), and the Web UI exposes 16 validated overrides via `/api/settings` (`server/settings_schema.py`). Below are the primary wired settings read by `ALPRPipeline`:

```yaml
detection:
  model_path: models/detection/yolov8_finetuned_v2_best.pt
  confidence_threshold: 0.25
  iou_threshold: 0.45
  device: cuda                    # cuda | cpu

recognition:
  use_gpu: true                   # Falls back to CPU with warning on Windows
  lang: en
  regex: '^\d{2}[A-Z]{3}\d{3}$'   # GTA V license plate pattern
  min_conf: 0.3
  prefer_largest_box: true
  mask_top_ratio: 0.0

tracking:
  max_age: 30                     # Consecutive missed frames before track expiry
  ocr_interval: 30                # Frames between OCR refreshes per track
  ocr_confidence_threshold: 0.7

preprocessing:
  enable_enhancement: true        # Retry OCR on enhanced crop if initial read fails
  min_width: 200
  use_clahe: true
  clahe_clip_limit: 2.0
  clahe_tile_grid_size: [8, 8]
  use_gaussian_blur: false
  gaussian_kernel_size: [3, 3]
  use_sharpening: true
  sharpen_strength: 1.0
```

See [docs/configuration_guide.md](docs/configuration_guide.md) for the complete reference and [configs/examples/](configs/examples) for preset variants.

### Output Formats

**Web UI summary CSV (`summary.csv`)** — one best reading per track:

```csv
track_id,text,confidence,first_frame,best_frame
1,12ABC345,0.9642,10,24
```

**CLI & Web UI detailed JSON (`results.json`):**

```json
{
  "statistics": {
    "frames_processed": 900,
    "total_frames": 900,
    "sample_rate": 1,
    "elapsed_time": 16.4,
    "fps": 54.88,
    "plates_detected": 412,
    "plates_recognized": 385,
    "unique_plates": 6
  },
  "frames": [
    {
      "frame": 10,
      "timestamp": 0.3333333333333333,
      "tracks": [
        {
          "id": 1,
          "text": "12ABC345",
          "ocr_confidence": 0.964,
          "detection_confidence": 0.892,
          "bbox": [100, 200, 180, 240],
          "age": 1
        }
      ]
    }
  ]
}
```

**CLI & Web UI detailed CSV (`results.csv`)** — columns: `frame,timestamp,track_id,text,ocr_confidence,detection_confidence,x1,y1,x2,y2,age`.

---

## Evaluation & Benchmarks

Measured results recorded on our local GTA V test sets (full breakdowns in [Detection Comparison Report](docs/dev/detection_comparison_report.md) and [Full Pipeline Evaluation Report](docs/dev/full_pipeline_evaluation_report.md)):

### Detection Model Comparison (178 Test Images Across 4 Conditions)

| Model | Detection Rate | Avg Confidence | Day-Clear | Day-Rain | Night-Clear | Night-Rain |
|-------|---------------|----------------|-----------|----------|-------------|------------|
| Baseline YOLOv8n | 77.53% (138/178) | 0.499 | 66.18% | 78.95% | 80.00% | 87.80% |
| Fine-Tuned V1 | 93.26% (166/178) | 0.799 | 89.71% | 100.00% | 96.00% | 92.68% |
| **Fine-Tuned V2 (default)** | **93.82% (167/178)** | **0.816** | **91.18%** | **100.00%** | **96.00%** | **92.68%** |

### End-to-End Pipeline Evaluation (10 Videos, 16,325 Frames)

- **Unique plates recognized**: 97 across day-clear, day-rain, night-clear, and night-rain footage
- **Average recognition confidence**: **93.12%** (95.96% day-clear, 92.67% day-rain, 92.07% night-rain, 91.40% night-clear)
- **Average processing speed**: **57.45 FPS** (local GPU benchmark)

### Reproducing Evaluation & Profiling

```powershell
# Evaluate detection on a directory of test images
python scripts/evaluation/evaluate_detection.py --test_dir outputs/test_images --output outputs/detection_results.json

# Generate Markdown summary from detection evaluation JSON
python scripts/evaluation/generate_evaluation_report.py --input outputs/detection_results.json --output outputs/detection_evaluation_report.md

# Evaluate OCR against ground truth
python scripts/evaluation/evaluate_ocr.py --test-images outputs/test_images --ground-truth datasets/ocr/ground_truth.txt --use-preprocessing

# Profile FPS, memory, and OCR interval tradeoffs on a video
python scripts/profiling/profile_pipeline.py --video path/to/video.mp4 --output-dir outputs/profiling --ocr-intervals 1,15,30,60
```

---

## Project Structure

```text
ALPR_GTA5/
├── configs/                 # Main pipeline_config.yaml and preset examples/
├── docs/                    # User/developer guides, dev reports, and architecture diagrams
│   ├── architecture/        # Interactive system-architecture.html diagram
│   ├── dev/                 # Evaluation reports, annotation & OCR notes
│   └── superpowers/         # Web UI design specs and implementation plans
├── models/
│   └── detection/           # Fine-tuned yolov8_finetuned_v2_best.pt & download helper
├── scripts/                 # CLI entry points (see scripts/README.md)
│   ├── process_video.py     # Main video processing CLI
│   ├── build_demo_samples.py
│   ├── annotation/          # Label Studio conversion & dataset validation
│   ├── data_ingestion/      # Frame extraction & metadata helpers
│   ├── diagnostics/         # GPU & dataset health checks
│   ├── evaluation/          # Detection, OCR, and end-to-end evaluators
│   ├── inference/           # Standalone image/video inference scripts
│   ├── profiling/           # Latency, FPS, and resource profiler
│   ├── training/            # YOLOv8 fine-tuning script
│   └── utils/               # Config schema validator
├── server/                  # FastAPI backend (REST, SSE, FIFO job runner, H.264 encoder)
│   ├── jobs/                # JobManager, JobStore, runner
│   └── routes/              # health, settings, jobs, downloads, images
├── src/                     # Core Python library
│   ├── detection/           # YOLOv8 wrapper & drawing helpers
│   ├── preprocessing/       # Upscaling, CLAHE, blur, sharpening
│   ├── recognition/         # PaddleOCR 3.x wrapper & GTA V post-processing
│   ├── tracking/            # PlateTrack state & lost-track cleanup
│   ├── pipeline/            # ALPRPipeline orchestrator, frame records, exports
│   └── utils/               # Config loading & video I/O
├── tests/                   # unit/, server/, integration/, and smoke/ (slow real-GPU)
├── web/                     # React + TypeScript + Tailwind v4 + shadcn/ui frontend
│   ├── public/samples/      # Published clips bundled only in the static demo build
│   ├── src/                 # API client, routes, pages, components, Vitest tests
│   └── vercel.json          # Static demo deployment config
├── AGENTS.md                # Contributor & AI-agent engineering guide
├── pyproject.toml           # Python project metadata & uv CUDA 12.6 config
└── requirements.txt         # Pip dependency list
```

---

## Development & Testing

### Running Tests

```powershell
# Fast library unit tests (no GPU, weights, or video required)
python -m pytest tests/unit

# Backend + library tests
python -m pytest tests/server tests/unit

# Frontend unit & component tests + typecheck
cd web
npm test
npm run typecheck
cd ..

# Real-GPU end-to-end acceptance smoke test (requires local GPU, weights, and footage)
python -m pytest tests/smoke -m slow
```

### Frontend Dev Server

For hot-reloading UI development against the live FastAPI backend, run the backend in one terminal (`python -m server --device cuda`) and Vite in another (`cd web && npm run dev`).

### Coding Conventions

- Follow PEP 8 with a 100-character line limit, type hints on function signatures, and Google-style docstrings.
- Use [Conventional Commits](https://www.conventionalcommits.org/) (`feat:`, `fix:`, `docs:`, `refactor:`, `test:`).
- Write a failing scoped test before changing runtime behavior.
- See [AGENTS.md](AGENTS.md) and [docs/developer_guide.md](docs/developer_guide.md) for architecture notes, known pitfalls, and extension guidelines.

---

## Troubleshooting

| Symptom | Fix |
|---------|-----|
| **Web UI returns 404 or blank page** | Build the live frontend first (`cd web; npm ci; npm run build`) so `web/dist/index.html` exists, then restart `python -m server`. |
| **OCR falls back to CPU on Windows** | Expected behavior with `paddlepaddle==3.2.2` CPU + PyTorch CUDA 12.6 in one process. Detection still runs on CUDA when started with `--device cuda`. |
| **`ModuleNotFoundError: No module named 'src'`** | Activate `.venv`, run commands from the repository root, or set `$env:PYTHONPATH = "$PWD"`. |
| **Single-image endpoint returns `409` busy** | Video jobs and single-image requests share one inference lock. Wait for the active video job to finish or cancel it. |
| **Annotated video will not play in browser** | Re-sync dependencies so `imageio-ffmpeg` is installed; the server encodes annotated outputs with bundled `libx264`. |

For more detailed diagnostics, see [docs/troubleshooting.md](docs/troubleshooting.md).

---

## Documentation

- **Users**: [User Guide](docs/user_guide.md) · [Configuration Guide](docs/configuration_guide.md) · [Troubleshooting](docs/troubleshooting.md)
- **Developers**: [Developer Guide](docs/developer_guide.md) · [API Reference](docs/api_reference.md) · [Project Structure](docs/project_structure.md) · [Scripts Overview](scripts/README.md) · [AGENTS.md](AGENTS.md)
- **Research & Reports**: [Detection Comparison](docs/dev/detection_comparison_report.md) · [Full Pipeline Evaluation](docs/dev/full_pipeline_evaluation_report.md) · [OCR Confusion Correction](docs/dev/ocr_confusion_correction.md) · [Annotation Guide](docs/dev/annotation_guide.md) · [Frame Sampling Guide](docs/dev/frame_sampling_guide.md)

---

## Acknowledgments

- **Base Detection Weights**: [yasirfaizahmed/license-plate-object-detection](https://huggingface.co/yasirfaizahmed/license-plate-object-detection)
- **Detection & Tracking**: [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics) & ByteTrack
- **OCR**: [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR) / PaddlePaddle
- **Web Stack**: [FastAPI](https://fastapi.tiangolo.com/), [React](https://react.dev/), [Tailwind CSS](https://tailwindcss.com/), and [shadcn/ui](https://ui.shadcn.com/)

## Disclaimer

This project was developed for educational and research purposes (AIST4010). Please respect Rockstar Games' terms of service when recording or using GTA V gameplay content.
