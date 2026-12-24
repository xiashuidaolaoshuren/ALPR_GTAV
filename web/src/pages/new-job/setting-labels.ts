/** Display text for settings the backend declares. A key missing here shows as its own key. */
export const SETTING_LABELS: Record<string, { label: string; help: string }> = {
  "detection.confidence_threshold": {
    label: "Detection confidence threshold",
    help: "Minimum detector score for a plate box. Default 0.25.",
  },
  "detection.iou_threshold": {
    label: "Detection IOU threshold",
    help: "Overlap above which duplicate boxes are merged. Default 0.45.",
  },
  "tracking.ocr_interval": {
    label: "OCR interval",
    help: "Re-run OCR on a track after this many frames since its last attempt. Default 30.",
  },
  "recognition.min_conf": {
    label: "Minimum OCR confidence",
    help: "OCR readings below this confidence are discarded. Default 0.30.",
  },
  "recognition.regex": {
    label: "Plate regex",
    help: "Readings that don't match are rejected. Default matches plates like 12ABC345.",
  },
  "tracking.ocr_confidence_threshold": {
    label: "OCR confidence threshold",
    help: "While a track's reading is below this, OCR is retried on every frame. Default 0.70.",
  },
  "tracking.max_age": {
    label: "Track max age",
    help: "A track is dropped after this many consecutive frames without a detection. Default 30.",
  },
  "preprocessing.enable_enhancement": {
    label: "Enhance plate on retry",
    help: "If the first OCR read fails, retry once on an enhanced crop. The settings below apply only to that retry. Default on.",
  },
  "preprocessing.min_width": {
    label: "Minimum plate width",
    help: "Narrower crops are enlarged to this width in pixels. Default 200.",
  },
  "preprocessing.use_gaussian_blur": {
    label: "Gaussian blur",
    help: "Smooths image noise. Default off.",
  },
  "preprocessing.gaussian_kernel_size": {
    label: "Blur kernel size",
    help: "Width and height in pixels, odd numbers only. Larger blurs more. Default 3 × 3.",
  },
  "preprocessing.use_clahe": {
    label: "Local contrast (CLAHE)",
    help: "Evens out contrast in dark or uneven lighting. Default on.",
  },
  "preprocessing.clahe_clip_limit": {
    label: "Contrast limit",
    help: "Higher adds more contrast, and more noise. Default 2.00.",
  },
  "preprocessing.clahe_tile_grid_size": {
    label: "Contrast grid size",
    help: "Columns and rows the crop is split into. Default 8 × 8.",
  },
  "preprocessing.use_sharpening": {
    label: "Sharpening",
    help: "Sharpens character edges. Default on.",
  },
  "preprocessing.sharpen_strength": {
    label: "Sharpening strength",
    help: "0 has no effect; higher is sharper. Default 1.00.",
  },
};
