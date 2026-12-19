import type { Job } from "@/api/types";

/** One recognized-track row as the Results view renders it. */
export interface ResultRow {
  trackId: number;
  plate: string;
  confidencePct: string;
  sightingStartSec: number;
  bestSec: number;
  bestFrame: number;
  /** Other track ids that read the same plate text. */
  alsoTracks: number[];
}

/** View-model for the shared Results view. Components bind to this, never to raw job JSON. */
export interface ResultsVm {
  rows: ResultRow[];
}

/** Map a finished job to the Results view-model. Times are seconds at the video's fps. */
export function toResultsViewModel(job: Job): ResultsVm {
  const fps = job.video_info?.fps ?? 0;
  const toSec = (frame: number) => (fps > 0 ? frame / fps : 0);
  const summary = job.summary ?? [];
  const idsByPlate = new Map<string, number[]>();
  for (const track of summary) {
    idsByPlate.set(track.text, [...(idsByPlate.get(track.text) ?? []), track.track_id]);
  }
  return {
    rows: summary.map((track) => ({
      trackId: track.track_id,
      plate: track.text,
      confidencePct: (track.confidence * 100).toFixed(1),
      sightingStartSec: toSec(track.first_frame),
      bestSec: toSec(track.best_frame),
      bestFrame: track.best_frame,
      alsoTracks: (idsByPlate.get(track.text) ?? []).filter((id) => id !== track.track_id),
    })),
  };
}
