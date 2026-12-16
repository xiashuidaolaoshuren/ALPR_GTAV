# Project Structure Documentation

This document provides detailed explanations of the GTA V ALPR project directory structure, module responsibilities, data flow, and file placement guidelines.

## Directory Overview

```
ALPR_GTA5/
├── src/                    # Source code modules (detection, recognition, tracking, etc.)
├── gui/                    # Streamlit GUI application and components
├── datasets/               # Training and validation data
├── models/                 # Model weights storage
├── configs/                # Configuration files (YAML)
├── scripts/                # Componentized CLI tools (no wrappers)
├── server/                 # FastAPI backend for the web UI
├── tests/                  # Test suite (unit, integration and server)
├── docs/                   # Project documentation
├── outputs/                # Processing results and logs
├── .venv/                  # Python virtual environment
└── shrimp_data/            # Task management data
```

## Data Flow Architecture

The ALPR system follows a pipeline architecture with four main stages:

```
Video Input
    ↓
┌─────────────────────────────────────────┐
│ 1. DETECTION (YOLOv8)                   │
│    - Detect license plate bounding boxes│
│    - Apply confidence filtering         │
│    - Non-Maximum Suppression (NMS)      │
└─────────────────┬───────────────────────┘
                  ↓
┌─────────────────────────────────────────┐
│ 2. TRACKING (ByteTrack)                 │
│    - Associate detections across frames │
│    - Maintain track identity            │
│    - Determine when to run OCR          │
└─────────────────┬───────────────────────┘
                  ↓
┌─────────────────────────────────────────┐
│ 3. PREPROCESSING (Optional)             │
│    - CLAHE contrast enhancement         │
│    - Sharpening for text clarity        │
│    - Gaussian blur for noise reduction  │
└─────────────────┬───────────────────────┘
                  ↓
┌─────────────────────────────────────────┐
│ 4. RECOGNITION (PaddleOCR)              │
│    - Detect text in plate crops         │
│    - Recognize characters               │
│    - Validate against regex pattern     │
└─────────────────┬───────────────────────┘
                  ↓
            Results Output
```

### Pipeline Orchestration

The `ALPRPipeline` class in `src/pipeline/alpr_pipeline.py` orchestrates all stages:

1. **Frame Input**: Receives BGR video frame
2. **Detection + Tracking**: YOLOv8 with ByteTrack integration
3. **Track Management**: Update existing tracks, create new ones
4. **Conditional OCR**: Run OCR only when `should_run_ocr()` returns True
5. **Track Cleanup**: Remove lost tracks older than `max_age`
6. **Result Aggregation**: Return dictionary of active tracks

---

## GUI Architecture

The GUI is built with Streamlit and uses a component-based architecture with background threading for video processing.

### Component Hierarchy

```
app.py (Main Entry Point)
    ├── Session State Initialization
    ├── Logging Configuration
    └── Layout
        ├── Sidebar
        │   └── ControlPanel
        │       ├── File Upload
        │       ├── Parameter Sliders
        │       ├── Device Selection
        │       └── Start/Stop Buttons
        ├── Main Area
        │   ├── Title & Info
        │   ├── VideoDisplay
        │   │   ├── Frame Placeholder (st.empty())
        │   │   └── Overlay Rendering (draw_tracks_on_frame)
        │   └── InfoPanel (Tabs)
        │       ├── Status Tab (metrics, latest recognitions)
        │       └── Logs Tab (real-time log stream)
        └── Background Thread
            └── GUIPipelineWrapper
                ├── Pipeline Initialization
                ├── Frame Processing Loop
                ├── Result Queue Management
                └── Error Handling
```

### Threading Model

The GUI uses a **single background thread** for video processing to avoid blocking the Streamlit UI:

**Main Thread (Streamlit)**:
- Handles UI rendering and user interactions
- Updates displays with results from queue
- Manages session state

**Background Thread**:
- Processes video frames through ALPR pipeline
- Pushes results to thread-safe queue
- Handles pipeline errors and cleanup

**Communication**:
- **Queue**: `queue.Queue()` for thread-safe result passing
- **Session State**: `st.session_state.processing` flag for control
- **Stop Event**: `threading.Event()` for graceful shutdown

### Session State Management

Streamlit's `st.session_state` is used to persist data across reruns:

Key session state variables:
- `pipeline`: Cached ALPRPipeline instance
- `processing`: Boolean flag (True when processing video)
- `video_handler`: VideoHandler instance for file management
- `video_info`: Dictionary with video metadata (fps, frame_count, duration)
- `results`: List of recent recognition results
- `log_handler`: StreamlitLogHandler for capturing logs
- `config`: Current pipeline configuration dictionary

**Important**: Session state is per-user, allowing multiple users to use the GUI simultaneously.

---

## GUI Module (`gui/`)

Streamlit-based graphical user interface for interactive ALPR processing.

### `gui/app.py`
**Purpose**: Main entry point for the GUI application

**Key Responsibilities:**
- Initialize Streamlit page configuration
- Setup session state variables
- Configure logging handlers
- Render main layout (sidebar, main area, info panel)
- Handle video upload and processing workflow

### `gui/components/`
**Purpose**: Reusable GUI components

**Components:**

#### `control_panel.py`
- File upload widget (st.file_uploader)
- Configuration sliders (confidence, IOU, OCR interval)
- Device selection dropdown
- Start/Stop processing buttons
- Manages `st.session_state.config`

#### `video_display.py`
- Real-time frame display using st.empty()
- Overlay rendering (bounding boxes, text, track IDs)
- FPS counter and performance metrics
- Frame update optimization

#### `info_panel.py`
- Tabbed interface (Status + Logs)
- Status tab: Detection count, latest recognitions, per-track status
- Logs tab: Real-time log streaming with color-coding
- Auto-scroll to latest entries

### `gui/utils/`
**Purpose**: GUI utility functions and helpers

**Utilities:**

#### `pipeline_wrapper.py`
- `GUIPipelineWrapper`: Thread-safe pipeline integration
- Background thread management
- Result queue handling
- `@st.cache_resource` for model caching

#### `video_handler.py`
- VideoHandler class for temporary file management
- Video metadata extraction (fps, frame_count, duration)
- Frame reading with cv2.VideoCapture
- Cleanup on session end

#### `logging_handler.py`
- StreamlitLogHandler: Custom logging handler
- Captures logs to in-memory buffer
- Thread-safe log access
- Color-coded log levels (INFO=blue, WARNING=orange, ERROR=red)

#### `performance.py`
- UpdateBatcher: Frame update rate limiter
- Prevents excessive UI updates
- Configurable batch size and time window

### `gui/electron/`
**Purpose**: Desktop application packaging (Electron wrapper)

**Contents:**
- Electron main process script
- Package configuration
- Build scripts for Windows/Mac/Linux
- Icon files and assets

---

## Source Code (`src/`)

The main source code organized into functional modules following a modular architecture pattern.

### `src/detection/`
**Purpose**: License plate detection using YOLOv8

**Key Responsibilities:**
- Load pre-trained YOLOv8 detection model
- Perform inference on images/video frames
- Parse detection results and extract bounding boxes
- Apply confidence filtering and Non-Maximum Suppression (NMS)
- Visualization of detection results

**Expected Files:**
- `model.py` - YOLOv8 model loading and inference
- `utils.py` - Detection utilities (NMS, coordinate conversion, visualization)
- `config.py` - Detection-specific configuration handling
- `__init__.py` - Module initialization

**Example Usage:**
```python
from src.detection import LicensePlateDetector

detector = LicensePlateDetector(config)
detections = detector.detect(image)
```

### `src/recognition/`
**Purpose**: Text recognition from detected license plate regions using PaddleOCR

**Key Responsibilities:**
- Initialize PaddleOCR engine
- Preprocess cropped plate images for OCR
- Extract text from plate images
- Post-process OCR results (filtering, formatting)
- Confidence scoring

**Expected Files:**
- `model.py` - PaddleOCR initialization and inference
- `preprocessor.py` - Image preprocessing for OCR
- `postprocessor.py` - Text cleaning and validation
- `utils.py` - Recognition utilities
- `__init__.py` - Module initialization

**Example Usage:**
```python
from src.recognition import PlateRecognizer

recognizer = PlateRecognizer(config)
text, confidence = recognizer.recognize(plate_crop)
```

### `src/tracking/`
**Purpose**: Multi-object tracking to maintain plate identity across frames

**Key Responsibilities:**
- Implement ByteTrack or IOU-based tracking
- Associate detections across frames
- Manage track lifecycle (creation, update, deletion)
- Optimize OCR calls using tracking information
- Track state management

**Expected Files:**
- `tracker.py` - Main tracking implementation
- `track.py` - Track object definition
- `association.py` - Detection-to-track matching algorithms
- `utils.py` - Tracking utilities
- `__init__.py` - Module initialization

**Example Usage:**
```python
from src.tracking import PlateTracker

tracker = PlateTracker(config)
tracked_plates = tracker.update(detections, frame_id)
```

### `src/preprocessing/`
**Purpose**: Image enhancement and preprocessing utilities

**Key Responsibilities:**
- Image quality enhancement (CLAHE, sharpening)
- Noise reduction (Gaussian blur, denoising)
- Image normalization and resizing
- Color space conversions
- Data augmentation (during training)

**Expected Files:**
- `enhancer.py` - Image enhancement functions
- `augmentation.py` - Data augmentation pipeline
- `transforms.py` - Image transformation utilities
- `utils.py` - Preprocessing utilities
- `__init__.py` - Module initialization

**Example Usage:**
```python
from src.preprocessing import ImageEnhancer

enhancer = ImageEnhancer(config)
enhanced_image = enhancer.enhance(image)
```

### `src/pipeline/`
**Purpose**: Orchestrate the complete ALPR workflow

**Key Responsibilities:**
- Integrate detection, recognition, and tracking modules
- Manage end-to-end processing pipeline
- Handle video/batch processing
- Coordinate module interactions
- Result aggregation and output

**Expected Files:**
- `alpr_pipeline.py` - Main pipeline class and `process_frame`
- `utils.py` - Frame drawing and track serialization utilities
- `exports.py` - Shared detailed JSON and CSV source writers
- `frame_records.py` - Shared detailed per-frame snapshots and statistics
- `__init__.py` - Module initialization

**Example Usage:**
```python
import cv2
from src.pipeline import ALPRPipeline

pipeline = ALPRPipeline("configs/pipeline_config.yaml")
frame = cv2.imread("frame.jpg")
tracks = pipeline.process_frame(frame)
```

### `src/utils/`
**Purpose**: Common utilities and helper functions

**Key Responsibilities:**
- Configuration file loading and validation (ConfigLoader)
- Logging setup and management
- File I/O operations
- Visualization utilities
- Common helper functions

**Expected Files:**
- `config.py` - ConfigLoader class (✓ implemented)
- `logger.py` - Logging configuration
- `visualization.py` - Drawing and annotation utilities
- `io_utils.py` - File reading/writing helpers
- `metrics.py` - Evaluation metrics
- `__init__.py` - Module initialization

---

## Datasets (`datasets/`)

Training, validation, and test data for the ALPR system.

### `datasets/lpr/`
**Purpose**: YOLO format dataset for license plate detection

**Structure:**
```
lpr/
├── data.yaml              # Dataset configuration
├── train/
│   ├── images/           # Training images (.jpg, .png)
│   └── labels/           # YOLO annotations (.txt)
├── valid/
│   ├── images/           # Validation images
│   └── labels/           # YOLO annotations
└── test/
    ├── images/           # Test images
    └── labels/           # YOLO annotations (optional)
```

**YOLO Annotation Format:**
Each `.txt` file contains one line per object:
```
<class_id> <x_center> <y_center> <width> <height>
```
- `class_id`: Always 0 for license plates
- Coordinates: Normalized to [0.0, 1.0] relative to image dimensions
- Example: `0 0.512 0.384 0.156 0.089`

**data.yaml Format:**
```yaml
path: datasets/lpr
train: train/images
val: valid/images
test: test/images

nc: 1  # Number of classes
names: ['license_plate']  # Class names
```

### `datasets/ocr/`
**Purpose**: OCR training data (optional, for fine-tuning)

**Structure:**
```
ocr/
└── images/               # Cropped license plate images
    ├── plate_001.jpg
    ├── plate_002.jpg
    └── ...
```

---

## Models (`models/`)

Storage for trained model weights and checkpoints.

### `models/detection/`
**Purpose**: YOLOv8 detection model weights

**Expected Files:**
- `yolov8n.pt` - Nano model (fastest, less accurate)
- `yolov8s.pt` - Small model (balanced)
- `yolov8m.pt` - Medium model (more accurate)
- `best.pt` - Best checkpoint from training
- `last.pt` - Latest checkpoint

**Note:** Models are not tracked in Git (excluded by `.gitignore`).

### `models/recognition/`
**Purpose**: PaddleOCR model weights

**Expected Files:**
- PaddleOCR models are automatically downloaded to user cache
- Custom fine-tuned models can be placed here
- Model configuration files

---

## Configuration (`configs/`)

YAML configuration files for all modules.

### `pipeline_config.yaml`
**Purpose**: Main configuration file for the ALPR pipeline

**Sections:**
- `detection`: YOLOv8 model path, thresholds, device settings
- `recognition`: PaddleOCR language, GPU settings, thresholds
- `tracking`: Tracker type, matching thresholds, OCR optimization
- `preprocessing`: Enhancement settings, augmentation parameters
- `pipeline`: Output settings, logging configuration

**Usage:**
```python
from src.utils.config import ConfigLoader

config = ConfigLoader.load_yaml('configs/pipeline_config.yaml')
detection_config = config['detection']
```

---

## Scripts (`scripts/`)

All runnable CLI entrypoints live directly inside their functional subfolders.
There are no root-level Python shims—call the scripts from their component
directory paths.

```
scripts/
├── data_ingestion/      # Frame extraction, metadata generation, cleaning
├── annotation/          # Label Studio helpers and converters
├── inference/           # Single-image and video inference utilities
├── evaluation/          # Evaluation, reporting, visualisation scripts
├── diagnostics/         # GPU checks, dataset quality analysers
└── profiling/           # Pipeline performance profiling and optimization tools
```

Each subdirectory ships with its own README describing responsibilities,
required arguments, and output conventions. Add new tooling inside the
appropriate folder so the invocation path mirrors the workflow grouping.

---

## Server (`server/`)

FastAPI backend for the web UI, launched with `python -m server --device cpu|cuda`.

**Key Responsibilities:**
- `jobs/store.py` - Persist job metadata and folder layout
- `jobs/runner.py` - Process one video job through the pipeline, encoder and shared exports
- `jobs/manager.py` - FIFO single worker, cancellation, finalization and restart recovery
- `events.py` - Per-job `events.ndjson` log, replay and SSE streaming
- `encode.py` - Browser-aware video codec fallback and integrity checks
- `routes/` - Health, settings, job, download and lifecycle endpoints
- `app.py`, `models.py`, `settings_schema.py`, `results.py` - Shared model host, settings validation and summary outputs

---

## Tests (`tests/`)

Test suite following pytest conventions.

### `tests/unit/`
**Purpose**: Unit tests for individual components

**Expected Test Files:**
- `test_detection.py` - Detection module tests
- `test_recognition.py` - Recognition module tests
- `test_tracking.py` - Tracking module tests
- `test_preprocessing.py` - Preprocessing tests
- `test_config.py` - ConfigLoader tests

**Example Test:**
```python
def test_config_loader():
    config = ConfigLoader.load_yaml('configs/pipeline_config.yaml')
    assert 'detection' in config
    assert config['detection']['confidence_threshold'] == 0.25
```

### `tests/integration/`
**Purpose**: Integration tests for module interactions

**Expected Test Files:**
- `test_pipeline.py` - End-to-end pipeline tests
- `test_detection_recognition.py` - Detection + OCR workflow
- `test_video_processing.py` - Video processing tests

### `tests/server/`
**Purpose**: FastAPI and job-lifecycle tests using scripted pipelines and temporary job folders

**Expected Test Files:**
- `test_job_runner.py`, `test_job_manager.py`, `test_jobs_api.py` - Runner, queue/cancellation and REST/SSE behavior
- `test_events.py`, `test_encode.py`, `test_results.py` - Event log, encoding fallback and best-reading summaries
- `helpers.py` - Shared polling helper for server tests

### `tests/data/`
**Purpose**: Test fixtures and sample data

**Contents:**
- Sample images for testing
- Expected output files
- Mock configuration files

---

## Documentation (`docs/`)

Project documentation and guides.

### Expected Documents:

**`project_structure.md`** (✓ this file)
- Directory structure explanation
- Module responsibilities
- File placement guidelines

**`data_collection_strategy.md`** (Week 1, Task 4)
- GTA V data collection methods
- ScriptHookV integration guide
- Capture scenarios and best practices

**`api_reference.md`** (Future)
- API documentation for all modules
- Function signatures and examples

**`training_guide.md`** (Week 3+)
- How to fine-tune YOLOv8
- PaddleOCR training instructions
- Best practices and tips

---

## Outputs (`outputs/`)

Processing results, logs, and intermediate files.

### Expected Contents:

**Logs:**
- `alpr_pipeline.log` - Main pipeline logs
- `environment_setup.log` - GPU verification logs

**Results:**
- `annotated_images/` - Images with bounding boxes and text
- `annotated_videos/` - Processed video files
- `crops/` - Extracted license plate crops
- `results.csv` - Detection/recognition results table

**Checkpoints:**
- `training_checkpoints/` - Model training checkpoints (Week 3+)

**Visualizations:**
- `detection_plots/` - Performance plots
- `confusion_matrices/` - Evaluation visualizations

---

## File Naming Conventions

### Images:
```
<scene>_<condition>_<frame_number>.jpg
Example: highway_day_00123.jpg, parking_night_00456.jpg
```

### Labels (YOLO):
```
<image_name>.txt (matching image filename)
Example: highway_day_00123.txt
```

### Scripts:
```
<action>_<target>.py
Example: detect_image.py, train_detection_model.py
```

### Modules:
```
lowercase_with_underscores.py
Example: license_plate_detector.py, ocr_recognizer.py
```

### Test Files:
```
test_<module_name>.py
Example: test_detection.py, test_pipeline.py
```

---

## Module Import Patterns

### Recommended Import Style:

```python
# Absolute imports from project root
from src.detection import LicensePlateDetector
from src.recognition import PlateRecognizer
from src.tracking import PlateTracker
from src.utils.config import ConfigLoader
from src.utils.logger import setup_logger

# Use module-level imports to expose key classes
# in each module's __init__.py
```

### Module __init__.py Pattern:

```python
# src/detection/__init__.py
from .model import LicensePlateDetector
from .utils import visualize_detections, apply_nms

__all__ = ['LicensePlateDetector', 'visualize_detections', 'apply_nms']
```

---

## Best Practices

### Code Organization:

1. **One class per file** for main components
2. **Utils files** for helper functions
3. **Config files** separate from logic
4. **Type hints** for all function signatures
5. **Docstrings** (Google style) for all public APIs

### File Placement:

- **Models**: Save to `models/<module>/`
- **Datasets**: Organize in `datasets/<dataset_name>/`
- **Outputs**: Write to `outputs/<category>/`
- **Logs**: Write to `outputs/<module>_<date>.log`
- **Tests**: Mirror src structure in tests/unit/

### Configuration:

- **No hardcoded paths** - use config files
- **Environment-specific settings** in config
- **Validation** for all loaded configs
- **Defaults** provided for optional parameters

---

## Development Workflow

### Adding a New Module:

1. Create directory in `src/<module_name>/`
2. Add `__init__.py` with module docstring
3. Implement main functionality in `<feature>.py`
4. Add utilities in `utils.py`
5. Create unit tests in `tests/unit/test_<module_name>.py`
6. Update `configs/pipeline_config.yaml` if needed
7. Document in this file

### Adding a New Script:

1. Create script in the appropriate component folder
    (e.g. `scripts/data_ingestion/<script_name>.py`)
2. Add argparse for CLI parameters
3. Import from src modules (not copy code)
4. Add logging and error handling
5. Document usage in README.md
6. Create integration test if applicable

### Adding New Data:

1. Organize in appropriate datasets/ subdirectory
2. Follow naming conventions
3. Update data.yaml if YOLO format
4. Add to .gitignore if large files
5. Document in README.md

---

## Version Control Strategy

### Tracked Files:
- Source code (`src/`)
- Configuration templates (`configs/`)
- Scripts (`scripts/` component subpackages + wrappers)
- Tests (`tests/`)
- Documentation (`docs/`)
- Requirements (`requirements.txt`)
- Project files (`.gitignore`, `README.md`, etc.)

### Ignored Files:
- Model weights (`models/`)
- Datasets (`datasets/`)
- Outputs (`outputs/`)
- Virtual environments (`.venv/`)
- Cache files (`__pycache__/`, `*.pyc`)
- IDE settings (`.vscode/`, `.idea/`)

---

## References

- **Coding Standards**: Follow `shrimp-rules.md`
- **YOLO Format**: [Ultralytics Documentation](https://docs.ultralytics.com/)
- **PaddleOCR**: [PaddleOCR GitHub](https://github.com/PaddlePaddle/PaddleOCR)
- **ByteTrack**: [ByteTrack Paper](https://arxiv.org/abs/2110.06864)

---

**Document Version**: 1.2  
**Last Updated**: 2025-10-10 (Wrapper removal + docs refresh)  
**Status**: Up-to-date with wrapper-free scripts layout
