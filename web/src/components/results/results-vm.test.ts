import { describe, expect, it } from "vitest";

import type { Job, TrackSummary } from "@/api/types";
import { toResultsViewModel } from "@/components/results/results-vm";

function doneJob(summary: TrackSummary[], overrides: Partial<Job> = {}): Job {
  return {
    id: "j1",
    status: "done",
    phase: null,
    progress: { frame: 100, total: 100, fps: 30, phase: "processing" },
    settings: {},
    source_filename: "clip.mp4",
    video_info: { fps: 30, width: 1280, height: 720, total_frames: 300, output: "annotated.mp4" },
    warnings: [],
    error: null,
    summary,
    created_at: "2026-12-17T09:30:00+00:00",
    ...overrides,
  };
}

describe("toResultsViewModel", () => {
  it("maps best and first frames to seconds using the video fps", () => {
    const vm = toResultsViewModel(
      doneJob([
        { track_id: 1, text: "48KTR219", confidence: 0.973, first_frame: 30, best_frame: 90 },
      ]),
    );

    expect(vm.rows).toHaveLength(1);
    const [row] = vm.rows;
    expect(row.trackId).toBe(1);
    expect(row.plate).toBe("48KTR219");
    expect(row.bestSec).toBe(3);
    expect(row.sightingStartSec).toBe(1);
    expect(row.bestFrame).toBe(90);
    expect(row.confidencePct).toBe("97.3");
  });

  it("keeps duplicate plate text as separate rows that name each other", () => {
    const vm = toResultsViewModel(
      doneJob([
        { track_id: 1, text: "48KTR219", confidence: 0.9, first_frame: 0, best_frame: 10 },
        { track_id: 4, text: "48KTR219", confidence: 0.8, first_frame: 40, best_frame: 50 },
      ]),
    );

    expect(vm.rows.map((row) => row.trackId)).toEqual([1, 4]);
    expect(vm.rows[0].alsoTracks).toEqual([4]);
    expect(vm.rows[1].alsoTracks).toEqual([1]);
  });
});
