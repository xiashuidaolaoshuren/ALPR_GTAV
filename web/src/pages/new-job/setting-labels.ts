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
};
