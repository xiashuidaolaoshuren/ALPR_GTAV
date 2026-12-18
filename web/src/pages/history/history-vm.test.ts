import { describe, expect, it } from "vitest";

import type { Job } from "@/api/types";
import { toHistoryRow } from "@/pages/history/history-vm";

function job(overrides: Partial<Job>): Job {
  return {
    id: "j1",
    status: "done",
    phase: null,
    progress: { frame: 100, total: 100, fps: 30, phase: "processing" },
    settings: {},
    source_filename: "clip.mp4",
    video_info: null,
    warnings: [],
    error: null,
    summary: null,
    created_at: "2026-12-17T09:30:00+00:00",
    ...overrides,
  };
}

describe("toHistoryRow", () => {
  it("shows a warning status for a done job that has warnings", () => {
    const row = toHistoryRow(job({ status: "done", warnings: ["Video may not play in browsers."] }));
    expect(row.statusKind).toBe("warning");
    expect(row.statusLabel).toBe("Done with warning");
  });

  it("shows a plain done status for a done job with no warnings", () => {
    const row = toHistoryRow(job({ status: "done", warnings: [] }));
    expect(row.statusKind).toBe("done");
    expect(row.statusLabel).toBe("Done");
  });

  it("shows a percent detail for a running job and blocks its delete", () => {
    const row = toHistoryRow(
      job({
        status: "running",
        phase: "processing",
        progress: { frame: 25, total: 100, fps: 28, phase: "processing" },
      }),
    );
    expect(row.statusKind).toBe("running");
    expect(row.detail).toBe("25%");
    expect(row.canDelete).toBe(false);
    expect(row.deleteBlockedReason).toMatch(/running jobs can't be deleted/i);
  });

  it("shows exports as the detail while finalizing, and blocks delete", () => {
    const row = toHistoryRow(job({ status: "running", phase: "finalizing" }));
    expect(row.statusKind).toBe("finalizing");
    expect(row.detail).toBe("exports");
    expect(row.canDelete).toBe(false);
  });

  it("shows a position-free queued status with no detail, and blocks delete", () => {
    const row = toHistoryRow(job({ status: "queued", progress: null }));
    expect(row.statusKind).toBe("queued");
    expect(row.detail).toBeNull();
    expect(row.canDelete).toBe(false);
    expect(row.deleteBlockedReason).toMatch(/queued jobs can't be deleted/i);
  });

  it("keeps a cancelled job's progress as its detail and allows delete", () => {
    const row = toHistoryRow(
      job({
        status: "cancelled",
        progress: { frame: 40, total: 100, fps: 28, phase: "processing" },
      }),
    );
    expect(row.statusKind).toBe("cancelled");
    expect(row.detail).toBe("40%");
    expect(row.canDelete).toBe(true);
  });

  it("formats the submitted time in UTC from created_at", () => {
    const row = toHistoryRow(job({ created_at: "2026-12-17T09:30:00+00:00" }));
    expect(row.submitted).toBe("2026-12-17 09:30 UTC");
  });
});
