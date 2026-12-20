import { describe, expect, it } from "vitest";

import type { Job } from "@/api/types";
import { toJobStats } from "@/pages/job/job-stats";

function doneJob(overrides: Partial<Job>): Job {
  return {
    id: "j1",
    status: "done",
    phase: null,
    progress: { frame: 3240, total: 3240, fps: 30, phase: "processing" },
    settings: {},
    source_filename: "clip.mp4",
    video_info: { fps: 30, width: 1920, height: 1080, total_frames: 3240, output: "annotated.mp4" },
    warnings: [],
    error: null,
    summary: [
      { track_id: 1, text: "48KTR219", confidence: 0.97, first_frame: 0, best_frame: 30 },
      { track_id: 2, text: "12ABC345", confidence: 0.88, first_frame: 60, best_frame: 150 },
    ],
    created_at: "2026-12-17T09:30:00+00:00",
    ...overrides,
  };
}

describe("toJobStats", () => {
  it("gives the track count, frame count and video length for a finished job", () => {
    expect(toJobStats(doneJob({}))).toEqual({
      tracks: "2",
      frames: "3,240",
      length: "01:48",
    });
  });

  it("shows dashes for frames and length when the video info is missing", () => {
    expect(toJobStats(doneJob({ video_info: null }))).toEqual({
      tracks: "2",
      frames: "—",
      length: "—",
    });
  });
});
