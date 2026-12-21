// Wire types for the ALPR server, hand-written from server/ (not generated).

export type JobStatus = "queued" | "running" | "done" | "failed" | "cancelled";
export type JobPhase = "processing" | "finalizing";

export interface Progress {
  frame: number;
  total: number;
  fps: number;
  phase: JobPhase;
}

export interface VideoInfo {
  fps: number;
  width: number;
  height: number;
  total_frames: number;
  output: string | null;
}

export interface TrackSummary {
  track_id: number;
  text: string;
  confidence: number;
  first_frame: number;
  best_frame: number;
}

export interface Job {
  id: string;
  status: JobStatus;
  phase: JobPhase | null;
  progress: Progress | null;
  settings: Record<string, unknown>;
  source_filename: string;
  video_info: VideoInfo | null;
  warnings: string[];
  error: string | null;
  summary: TrackSummary[] | null;
  /** ISO-8601 UTC timestamp of submission. */
  created_at: string;
}

export type JobEventType = "progress" | "plate" | "log" | "done" | "error";

/** One stored or streamed job event. `id` is the server's incrementing id. */
export interface JobEvent {
  id: number;
  type: JobEventType;
  data: unknown;
}

export interface HealthReport {
  status: string;
  models: { video_detector: boolean; image_detector: boolean; ocr: boolean };
  devices: { detection: string; ocr: string };
  warnings: string[];
  ffmpeg_available: boolean;
  busy: boolean;
}

export type SettingType = "number" | "integer" | "boolean" | "string" | "integer_pair";

export interface SettingDescriptor {
  key: string;
  type: SettingType;
  default: unknown;
  minimum?: number | null;
  maximum?: number | null;
  length?: number;
  odd?: boolean;
}

/** One plate read from a single image. `bbox` is [x1, y1, x2, y2] in image pixels. */
export interface ImagePlate {
  text: string;
  confidence: number;
  bbox: [number, number, number, number];
}

/** Response of `POST /api/images`; `annotated_png` is raw base64 PNG data. */
export interface ImageResult {
  plates: ImagePlate[];
  annotated_png: string;
}

export interface SettingsCatalog {
  basic: SettingDescriptor[];
  advanced: SettingDescriptor[];
}
