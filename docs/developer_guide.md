# Developer Guide

Complete guide for developers working on the GTA V ALPR system. Covers architecture, design decisions, development workflow, and contribution guidelines.

## Table of Contents

- [System Architecture](#system-architecture)
- [Web UI Architecture](#web-ui-architecture)
- [Design Decisions](#design-decisions)
- [Contributing Guidelines](#contributing-guidelines)
- [Development Workflow](#development-workflow)
- [Extension Points](#extension-points)
- [Testing](#testing)
- [Debugging](#debugging)

---

## System Architecture

### High-Level Overview

The system follows a **modular pipeline architecture** with clean separation of concerns:

```
┌──────────────────────────────────────────────────────┐
│                   User Interfaces                    │
│  ┌─────────────────────┐  ┌────────────────────────┐ │
│  │   Web UI (React)    │  │   Command-Line (CLI)   │ │
│  │  - Job progress     │  │  - Batch processing    │ │
│  │  - Single images    │  │  - Script automation   │ │
│  └──────────┬──────────┘  └───────────┬────────────┘ │
└─────────────┼─────────────────────────┼──────────────┘
              │                         │
              └────────┬────────────────┘
                       ↓
         ┌──────────────────────────────┐
         │      ALPRPipeline (Core)     │
         │                              │
         │  ┌────────┐  ┌────────────┐  │
         │  │ Config │  │ Logging    │  │
         │  └────────┘  └────────────┘  │
         └───────────┬──────────────────┘
                     ↓
     ┌──────────────────────────────────┐
     │      Processing Modules          │
     │                                  │
     │  ┌──────────┐  ┌──────────────┐  │
     │  │ Detection│  │  Recognition │  │
     │  │ (YOLOv8) │  │ (PaddleOCR)  │  │
     │  └──────────┘  └──────────────┘  │
     │                                  │
     │  ┌───────────┐  ┌──────────────┐  │
     │  │ Tracking  │  │Preprocessing │  │
     │  │(ByteTrack)│  │ (Enhance)    │  │
     │  └───────────┘  └──────────────┘  │
     └──────────────────────────────────┘
                     ↓
              ┌──────────────┐
              │   Outputs    │
              │ - Logs       │
              │ - Results    │
              │ - Videos     │
              └──────────────┘
```

### Core Pipeline Flow

**Input**: Video frame (numpy array, BGR format)

**Stage 1: Detection + Tracking**
```python
results = model.track(frame, conf=0.25, iou=0.45, persist=True)
# Returns: Bounding boxes + Track IDs from ByteTrack
```

**Stage 2: Track Management**
```python
for detection in results:
    if track_id not in tracks:
        tracks[track_id] = PlateTrack(...)  # Create new track
    else:
        tracks[track_id].update(bbox, confidence)  # Update existing
```

**Stage 3: Conditional OCR**
```python
if track.should_run_ocr(config):
    crop = frame[y1:y2, x1:x2]
    text, conf = recognize_text(crop, ocr_model, config)
    track.update_text(text, conf)
```

**Stage 4: Track Cleanup**
```python
# Remove lost tracks older than max_age
tracks = {id: t for id, t in tracks.items() 
          if t.is_active or t.age < max_age}
```

**Output**: Dictionary of `{track_id: PlateTrack}`

### Module Responsibilities

| Module | Purpose | Key Classes/Functions |
|--------|---------|----------------------|
| **detection** | Plate location | `load_detection_model()`, `detect_plates()` |
| **recognition** | Text extraction | `load_ocr_model()`, `recognize_text()` |
| **tracking** | Identity management | `PlateTrack`, `should_run_ocr()` |
| **preprocessing** | Image enhancement | `apply_clahe()`, `apply_sharpening()` |
| **pipeline** | Orchestration | `ALPRPipeline`, `process_frame()` |
| **utils** | Common utilities | `load_config()`, `read_video_frames()` |

---

## Web UI Architecture

The web UI is a FastAPI backend (`server/`) with a React frontend (`web/`). The backend runs video and image jobs through `ALPRPipeline`, and the frontend shows them live over REST and Server-Sent Events (SSE). The same frontend is also built as a static demo that needs no server. Module responsibilities are listed under [Server](project_structure.md#server-server).

```
FastAPI app (server/app.py, create_app)
    ├── lifespan: load models for --device cuda|cpu → app.state.model_host
    │       ├── video detector and OCR (shared by video jobs)
    │       └── image detector (single-image endpoint)
    └── JobManager (server/jobs/manager.py)
            ├── FIFO queue, one worker thread
            ├── runner (server/jobs/runner.py): reads the input, runs the pipeline, writes the annotated video and exports
            └── store (server/jobs/store.py): one folder per job under outputs/jobs
```

### Backend Behaviour

- The device is chosen once, when the server starts. `GET /api/health` reports the devices in use and any fallback warnings (OCR runs on CPU on Windows; see AGENTS.md).
- Jobs run first in, first out on one worker. `ALPRPipeline.reset()` runs before each job, so every job starts at track ID 1.
- Image detection and video jobs share one inference lock. While a job runs, an image request gets `409 inference_busy`.
- Progress and plate events are appended to `events.ndjson` in the job folder. `GET /api/jobs/{id}/events` resumes from `Last-Event-ID` and then streams live.
- A job that was running when the server stopped is marked `failed` with the message "Server restarted while this job was running." when the server starts again.
- A pipeline exception marks the job `failed` with the error message.

### Frontend Layout (`web/`)

- `src/routes.tsx` is the route table. The live build serves `/` (new job), `/jobs/:id`, `/history` and `/image`. The demo build (`VITE_MODE=demo`) serves one page.
- `src/pages/` has one folder per page. Logic lives in view-model and state modules (`*-vm.ts`, `*-state.ts`, `check-*.ts`) that are tested without rendering.
- `src/api/` is the REST and SSE client for the live build. `src/components/` holds the shared layout and UI components.
- `public/samples/` holds the published demo samples. Only the demo build includes them, and the demo loads only the selected sample's files.

`npm run build` writes the live build to `web/dist`, which the server serves. `npm run build:demo` writes the static demo to the same folder, and Vercel deploys it through `web/vercel.json`. Rebuild the live version before starting the server again.

---

## Design Decisions

### 1. Why FastAPI and React for the Web UI?

The Streamlit GUI reran its whole script on every interaction, polled with `st.rerun()`, showed no annotated frames while processing, and could not be deployed as a static page. The web UI moves processing into a FastAPI job runner with SSE updates, and the React frontend can be built as a static demo.

**Trade-off:** two languages and two build steps (`server/` and `web/`).

### 2. Threading vs Multiprocessing

**Choice: Threading**

**Rationale:**
- **Shared Memory**: No need to serialize/deserialize frames
- **Simplicity**: Easier to debug than multiprocessing
- **GIL**: Not a bottleneck (video I/O and GPU ops release GIL)
- **Job worker**: one worker thread runs jobs in first-in, first-out order

**When Multiprocessing Would Be Better:**
- CPU-intensive Python code (we use GPU for inference)
- Processing multiple videos in parallel
- Need true isolation between processes

### 3. Frame Processing

**Choice: every frame is processed.** The job runner reads each frame of the input (`reader.read_frames(1)`) and passes it to the pipeline. Progress and plate events are appended to `events.ndjson` as the job runs and streamed to the page over SSE, so the page never needs frame skipping to keep up.

**Trade-off:** a long video takes its full processing time; cancellation is checked at frame boundaries.

### 4. Model Loading

**Problem**: Model loading is slow (5-10 seconds), and users should not wait for it on every job.

**Solution**: Models load once, when the server starts (`ModelHost.load` in the app lifespan). Every job and image request uses the loaded models. The settings schema is built once at startup (`describe_settings`) and served from `GET /api/settings`.

**Limit**: Changing the device means restarting the server, because the device is fixed at startup.

### 5. OCR Optimization via Tracking

**Problem**: Running OCR every frame is slow (10-20ms per plate)

**Solution: Intelligent OCR Triggering**

```python
def should_run_ocr(self, config):
    """Determine if OCR should run for this track"""
    # Always run on first detection
    if self.age == 0:
        return True
    
    # Run if no text recognized yet
    if not self.text:
        return True
    
    # Run if enough frames have passed
    if self.frames_since_last_ocr >= config['ocr_interval']:
        return True
    
    # Skip if recent high-confidence text exists
    if self.ocr_confidence > config['ocr_confidence_threshold']:
        return False
    
    return False
```

**Impact:**
- ✅ 70% reduction in OCR calls
- ✅ 3-5x faster processing
- ⚠️ May miss text changes (mitigated by re-running OCR periodically)

**Configuration:**
- `ocr_interval`: Frames between OCR runs (default: 30)
- `ocr_confidence_threshold`: Minimum confidence to skip OCR (default: 0.7)

### 6. Error Handling Strategy

**Philosophy**: Fail fast in development, graceful degradation in production

**Levels of Error Handling:**

**Level 1: Input Validation**
```python
def process_frame(self, frame):
    if not isinstance(frame, np.ndarray):
        raise ValueError(f"Expected numpy array, got {type(frame)}")
    if frame.ndim != 3:
        raise ValueError(f"Expected 3D array, got shape {frame.shape}")
```

**Level 2: Module-Level Try-Catch**
```python
try:
    results = model.track(frame, ...)
except Exception as e:
    logger.error(f"Detection failed: {e}")
    return []  # Return empty results, continue processing
```

**Level 3: Pipeline-Level Recovery**
```python
def process_frame(self, frame):
    try:
        # ... processing ...
    except Exception as e:
        logger.error(f"Frame processing failed: {e}")
        self.error_count += 1
        if self.error_count > MAX_ERRORS:
            raise  # Fail after too many errors
        return {}  # Return empty tracks
```

**Web UI-specific:** the job worker catches pipeline exceptions and marks the job `failed` with the error message (`server/jobs/manager.py`), so the page shows the error.

---

## Contributing Guidelines

### Code Style

**PEP 8 Compliance:**
- 4 spaces for indentation (no tabs)
- 100-character line limit
- 2 blank lines between top-level definitions
- Use `snake_case` for functions and variables
- Use `PascalCase` for classes

**Docstrings:**
- Google-style docstrings for all public functions/classes
- Include: description, parameters, returns, raises, examples

**Example:**
```python
def recognize_text(image: np.ndarray, model: PaddleOCR, 
                   config: dict) -> Tuple[Optional[str], float]:
    """
    Recognize text from a plate crop using PaddleOCR.
    
    Args:
        image: Cropped plate image in BGR format
        model: Loaded PaddleOCR model
        config: Recognition configuration dict
    
    Returns:
        Tuple[Optional[str], float]: (recognized_text, confidence) 
            or (None, 0.0) if no valid text
    
    Raises:
        ValueError: If image is invalid
    
    Example:
        >>> text, conf = recognize_text(crop, ocr_model, config)
        >>> if text:
        ...     print(f"Recognized: {text} (conf={conf:.3f})")
    """
    ...
```

**Type Hints:**
- Use type hints for all function signatures
- Import from `typing` for complex types
- Use `Optional[T]` for nullable values

### Adding New Features

#### Adding a New Preprocessing Method

1. **Create function in `src/preprocessing/image_enhancement.py`:**
```python
def apply_bilateral_filter(image: np.ndarray, d: int = 9, 
                           sigma_color: float = 75, 
                           sigma_space: float = 75) -> np.ndarray:
    """
    Apply bilateral filter for edge-preserving smoothing.
    
    Args:
        image: Input image
        d: Diameter of pixel neighborhood
        sigma_color: Filter sigma in color space
        sigma_space: Filter sigma in coordinate space
    
    Returns:
        Filtered image
    """
    return cv2.bilateralFilter(image, d, sigma_color, sigma_space)
```

2. **Add to configuration schema (`configs/pipeline_config.yaml`):**
```yaml
preprocessing:
  use_bilateral_filter: true
  bilateral_d: 9
  bilateral_sigma_color: 75
  bilateral_sigma_space: 75
```

3. **Integrate into preprocessing pipeline:**
```python
def preprocess_plate(image, config):
    if config.get('use_bilateral_filter', False):
        image = apply_bilateral_filter(
            image,
            d=config['bilateral_d'],
            sigma_color=config['bilateral_sigma_color'],
            sigma_space=config['bilateral_sigma_space']
        )
    return image
```

4. **Add tests:**
```python
def test_bilateral_filter():
    image = np.random.randint(0, 255, (100, 200, 3), dtype=np.uint8)
    filtered = apply_bilateral_filter(image)
    assert filtered.shape == image.shape
    assert filtered.dtype == np.uint8
```

5. **Document in configuration guide:**
```markdown
#### `use_bilateral_filter`
- **Type**: Boolean
- **Description**: Apply edge-preserving smoothing
- **Recommended**: `true` for noisy images
```

#### Adding a New Web UI Component

1. Add the component under `web/src/components/` for shared UI, or under `web/src/pages/<page>/` for page-specific UI. Presentational components take props and do not fetch.
2. Put the state logic in a `*-vm.ts` or `*-state.ts` module and test it with Vitest (`npm test`).
3. Add the route in `web/src/routes.tsx` for the live build. Add it to the demo layout only if the demo should show it.
4. Run `npm test` and `npm run build` in `web/`.

### Pull Request Process

1. **Create Feature Branch:**
```bash
git checkout -b feature/your-feature-name
```

2. **Make Changes:**
- Follow code style guidelines
- Add/update tests
- Update documentation

3. **Test Locally:**
```bash
# Run tests
pytest tests/

# Check code style
flake8 src/ server/ scripts/

# Run type checking (optional)
mypy src/
```

4. **Commit:**
```bash
git add .
git commit -m "feat: Add bilateral filter preprocessing"
```

**Commit Message Format:**
- `feat:` New feature
- `fix:` Bug fix
- `docs:` Documentation only
- `style:` Code style changes
- `refactor:` Code refactoring
- `test:` Adding tests
- `chore:` Build/config changes

5. **Push and Create PR:**
```bash
git push origin feature/your-feature-name
```

6. **PR Description Template:**
```markdown
## Description
Brief description of changes

## Type of Change
- [ ] Bug fix
- [ ] New feature
- [ ] Breaking change
- [ ] Documentation update

## Testing
- [ ] Unit tests pass
- [ ] Integration tests pass
- [ ] Manual testing completed

## Checklist
- [ ] Code follows style guidelines
- [ ] Self-review completed
- [ ] Comments added for complex code
- [ ] Documentation updated
- [ ] No new warnings generated
```

---

## Development Workflow

### Setting Up Development Environment

1. **Clone Repository:**
```bash
git clone https://github.com/xiashuidaolaoshuren/ALPR_GTAV.git
cd ALPR_GTAV
```

2. **Create Virtual Environment:**
```bash
# Using venv
python -m venv .venv
.venv\Scripts\Activate.ps1  # Windows
source .venv/bin/activate   # Linux/Mac

# Or using conda
conda create -n alpr python=3.9
conda activate alpr
```

3. **Install Dependencies:**
```bash
# Install all dependencies
pip install -r requirements.txt

# Or use UV for faster installation
uv pip install -r requirements.txt

# Install development tools
pip install pytest flake8 black mypy
```

4. **Download Models:**
```bash
# Detection model (if not already present)
python models/detection/download_model.py

# OCR models are downloaded automatically on first use
```

5. **Verify Installation:**
```bash
# Run tests
pytest tests/ -v

# Check GPU availability
python -c "import torch; print(torch.cuda.is_available())"

# Start the web UI (run `npm run build` in web/ first)
python -m server --device cuda
```

### Running Tests

```bash
# Run all tests
pytest tests/

# Run specific test file
pytest tests/unit/test_detection.py

# Run with coverage
pytest tests/ --cov=src --cov-report=html

# Run only fast tests (skip slow integration tests)
pytest tests/ -m "not slow"

# Verbose output
pytest tests/ -v -s
```

### Debugging Techniques

#### Debugging Pipeline

**1. Enable Debug Logging:**
```python
import logging
logging.basicConfig(level=logging.DEBUG)
```

**2. Inspect Intermediate Results:**
```python
# In process_frame()
logger.debug(f"Detections: {len(detections)}")
logger.debug(f"Tracks: {list(tracks.keys())}")

# Save intermediate images
cv2.imwrite(f"debug/frame_{frame_count}.jpg", frame)
cv2.imwrite(f"debug/crop_{track_id}.jpg", crop)
```

**3. Use Breakpoints:**
```python
# In VS Code, set breakpoint and run debugger
# Or use pdb
import pdb; pdb.set_trace()
```

#### Debugging the Web UI

**1. Backend logs:** run the server in a terminal (`python -m server --device cuda`). Uvicorn logs each request, and job errors are logged with a traceback. Each job's `events.ndjson` in `outputs/jobs/<job id>/` holds its progress and log lines.

**2. Check the API directly:**
```powershell
curl.exe http://127.0.0.1:8000/api/health
curl.exe http://127.0.0.1:8000/api/jobs
```

**3. Browser:** in DevTools, the Network tab shows the `/events` stream and the Console shows frontend errors. For frontend work, run `npm run dev` in `web/`. Vite proxies `/api` to `127.0.0.1:8000`, so start the server first.

#### Common Debug Scenarios

**Issue: Model not loading**
```python
# Check paths
import os
print(os.path.exists('models/detection/yolov8_finetuned_v2_best.pt'))

# Check GPU
import torch
print(torch.cuda.is_available())
print(torch.cuda.get_device_name(0))
```

**Issue: OCR not working**
```python
# Test OCR directly
from src.recognition.model import load_ocr_model, recognize_text

config = {'use_gpu': True, 'lang': 'en', ...}
ocr_model = load_ocr_model(config)

# Test on sample image
import cv2
image = cv2.imread('test_plate.jpg')
text, conf = recognize_text(image, ocr_model, config)
print(f"Result: {text} (conf={conf})")
```

**Issue: Tracking not working**
```python
# Inspect track lifecycle
for track_id, track in tracks.items():
    print(f"Track {track_id}:")
    print(f"  Age: {track.age}")
    print(f"  Text: {track.text}")
    print(f"  Confidence: {track.ocr_confidence}")
    print(f"  Should run OCR: {track.should_run_ocr(config)}")
```

---

## Extension Points

### 1. Adding a New Detection Model

**Steps:**

1. **Create model loader:**
```python
# src/detection/model.py
def load_custom_model(model_path, device):
    """Load custom detection model"""
    model = CustomDetector(model_path)
    model.to(device)
    return model
```

2. **Add configuration option:**
```yaml
# configs/pipeline_config.yaml
detection:
  model_type: yolov8  # or 'custom'
  custom_model_path: models/detection/custom_model.pth
```

3. **Update pipeline initialization:**
```python
if config['detection']['model_type'] == 'yolov8':
    model = load_detection_model(...)
elif config['detection']['model_type'] == 'custom':
    model = load_custom_model(...)
```

### 2. Adding a New OCR Engine

**Steps:**

1. **Create OCR adapter:**
```python
# src/recognition/engines/tesseract_adapter.py
class TesseractAdapter:
    def __init__(self, config):
        self.config = config
        pytesseract.tesseract_cmd = config['tesseract_path']
    
    def recognize(self, image):
        text = pytesseract.image_to_string(image)
        return text, 1.0  # Tesseract doesn't return confidence
```

2. **Register adapter:**
```python
# src/recognition/model.py
OCR_ENGINES = {
    'paddleocr': PaddleOCRAdapter,
    'tesseract': TesseractAdapter,
    'easyocr': EasyOCRAdapter
}

def load_ocr_model(config):
    engine_type = config.get('engine', 'paddleocr')
    engine_class = OCR_ENGINES[engine_type]
    return engine_class(config)
```

### 3. Adding a New Tracker Algorithm

**Steps:**

1. **Implement tracker interface:**
```python
# src/tracking/algorithms/custom_tracker.py
class CustomTracker:
    def update(self, detections, frame_id):
        """Update tracks with new detections"""
        # Implement tracking logic
        return tracks
```

2. **Register tracker:**
```python
# src/tracking/tracker.py
TRACKERS = {
    'bytetrack': ByteTrack,
    'botsort': BotSort,
    'iou': IOUTracker,
    'custom': CustomTracker
}
```

3. **Update configuration:**
```yaml
tracking:
  tracker_type: custom
  custom_param1: value1
```

---

## Testing

### Test Organization

```
tests/
├── unit/                  # Fast, isolated tests
│   ├── test_detection.py
│   ├── test_recognition.py
│   ├── test_tracking.py
│   └── test_preprocessing.py
├── integration/           # Module interaction tests
│   ├── test_pipeline.py
│   └── test_pipeline_integration.py
├── server/                # Backend (TestClient, scripted fake pipeline)
├── smoke/                 # Slow real-GPU acceptance (-m slow)
└── data/                  # Test fixtures
    ├── sample_images/
    └── sample_videos/
```

### Writing Tests

**Unit Test Example:**
```python
import pytest
import numpy as np
from src.preprocessing.image_enhancement import apply_clahe

def test_apply_clahe():
    """Test CLAHE enhancement"""
    # Arrange
    image = np.random.randint(0, 255, (100, 200, 3), dtype=np.uint8)
    
    # Act
    enhanced = apply_clahe(image, clip_limit=2.0, tile_grid_size=(8, 8))
    
    # Assert
    assert enhanced.shape == image.shape
    assert enhanced.dtype == np.uint8
    assert not np.array_equal(enhanced, image)  # Image was modified

def test_apply_clahe_invalid_input():
    """Test CLAHE with invalid input"""
    with pytest.raises(ValueError):
        apply_clahe(None)
```

**Integration Test Example:**
```python
def test_complete_pipeline(sample_video_path):
    """Test end-to-end pipeline processing"""
    # Arrange
    pipeline = ALPRPipeline('configs/pipeline_config.yaml')
    
    # Act
    cap = cv2.VideoCapture(sample_video_path)
    ret, frame = cap.read()
    tracks = pipeline.process_frame(frame)
    
    # Assert
    assert isinstance(tracks, dict)
    assert all(isinstance(t, PlateTrack) for t in tracks.values())
```

### Test Fixtures

```python
@pytest.fixture
def sample_image():
    """Provide sample test image"""
    return cv2.imread('tests/data/sample_images/test_plate.jpg')

@pytest.fixture
def mock_pipeline(mocker):
    """Mock pipeline for testing"""
    mock = mocker.MagicMock()
    mock.process_frame.return_value = {}
    return mock
```

### Running Specific Tests

```bash
# Run tests matching pattern
pytest tests/ -k "test_detection"

# Run tests with markers
pytest tests/ -m "integration"

# Run failed tests only
pytest tests/ --lf

# Stop on first failure
pytest tests/ -x
```

---

## Debugging

### Common Issues

#### Issue 1: CUDA Out of Memory

**Symptoms:**
```
RuntimeError: CUDA out of memory
```

**Solutions:**
1. Reduce batch size in config
2. Use smaller image size (640 instead of 1056)
3. Close other GPU applications
4. Switch to CPU if necessary

```python
# Check GPU memory
import torch
print(torch.cuda.memory_allocated() / 1024**3, "GB")
print(torch.cuda.memory_reserved() / 1024**3, "GB")

# Clear cache
torch.cuda.empty_cache()
```

#### Issue 2: Job Page Stops Updating

**Symptoms:**
- Progress and rows stop changing while a job is running
- The job page does not show the final state

**Solutions:**
1. Reload the job page. It rebuilds from `GET /api/jobs/{id}` and replays `events.ndjson` over SSE.
2. Check the job's `status` in `GET /api/jobs/{id}`. If it is still `running` after a server restart, the server marks it `failed` when it starts.
3. Check the server console for an exception from the job worker.

```powershell
# Check the event log for the last recorded frame
Get-Content outputs\jobs\<job id>\events.ndjson -Tail 5
```

#### Issue 3: Tracks Lost Too Quickly

**Symptoms:**
- Plates detected but immediately lost
- Low recognized count

**Solutions:**
1. Increase `max_age` in tracking config
2. Lower `min_hits` requirement
3. Adjust `iou_threshold`

```python
# Debug: Monitor track lifecycle
logger.debug(f"Track {track_id}: age={track.age}, active={track.is_active}")
```

---

## Additional Resources

- **API Reference**: [docs/api_reference.md](api_reference.md)
- **Configuration Guide**: [docs/configuration_guide.md](configuration_guide.md)
- **User Guide**: [docs/user_guide.md](user_guide.md)
- **Troubleshooting**: [docs/troubleshooting.md](troubleshooting.md)
- **Project Structure**: [docs/project_structure.md](project_structure.md)

---

*Last updated: November 14, 2025*
