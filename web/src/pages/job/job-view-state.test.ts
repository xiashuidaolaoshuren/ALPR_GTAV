import { describe, expect, it } from "vitest";

import { canCancel, jobViewState } from "@/pages/job/job-view-state";

describe("jobViewState", () => {
  it("maps a queued job to queued and allows cancel", () => {
    const view = jobViewState({ status: "queued", phase: null });
    expect(view).toBe("queued");
    expect(canCancel(view)).toBe(true);
  });

  it("maps a running job in processing to processing and allows cancel", () => {
    const view = jobViewState({ status: "running", phase: "processing" });
    expect(view).toBe("processing");
    expect(canCancel(view)).toBe(true);
  });

  it("maps finalizing to its own state at 100% frames and blocks cancel", () => {
    const view = jobViewState({ status: "running", phase: "finalizing" });
    expect(view).toBe("finalizing");
    expect(canCancel(view)).toBe(false);
  });

  it("maps each terminal status and never allows cancel", () => {
    expect(jobViewState({ status: "done", phase: null })).toBe("done");
    expect(jobViewState({ status: "failed", phase: null })).toBe("failed");
    expect(jobViewState({ status: "cancelled", phase: null })).toBe("cancelled");
    expect(canCancel("done")).toBe(false);
    expect(canCancel("failed")).toBe(false);
    expect(canCancel("cancelled")).toBe(false);
  });
});
