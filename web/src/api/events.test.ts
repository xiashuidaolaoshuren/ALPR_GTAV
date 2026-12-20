import { describe, expect, it } from "vitest";

import { initialJobEvents, reduceJobEvent } from "@/api/events";

describe("reduceJobEvent", () => {
  it("applies a progress event: progress, phase, fps and streaming status", () => {
    const next = reduceJobEvent(initialJobEvents(), {
      id: 1,
      type: "progress",
      data: { frame: 5, total: 100, fps: 12.5, phase: "processing" },
    });
    expect(next.status).toBe("streaming");
    expect(next.progress).toEqual({ frame: 5, total: 100, fps: 12.5, phase: "processing" });
    expect(next.lastId).toBe(1);
  });
});

describe("plate events", () => {
  const plate = (id: number, track_id: number, text: string, confidence: number) => ({
    id,
    type: "plate" as const,
    data: { track_id, text, confidence, first_frame: 1, best_frame: id },
  });

  it("updates an existing track row instead of duplicating it, keeping order", () => {
    let state = initialJobEvents();
    state = reduceJobEvent(state, plate(1, 7, "11ABC222", 0.5));
    state = reduceJobEvent(state, plate(2, 9, "22DEF333", 0.8));
    state = reduceJobEvent(state, plate(3, 7, "11ABC223", 0.9));
    expect(state.rows.map((r) => [r.track_id, r.text, r.confidence])).toEqual([
      [7, "11ABC223", 0.9],
      [9, "22DEF333", 0.8],
    ]);
  });
});

describe("log events", () => {
  it("appends each log message in order", () => {
    let state = initialJobEvents();
    state = reduceJobEvent(state, { id: 1, type: "log", data: { message: "Processing video." } });
    state = reduceJobEvent(state, { id: 2, type: "log", data: { message: "Results exported." } });
    expect(state.logs).toEqual(["Processing video.", "Results exported."]);
    expect(state.lastId).toBe(2);
  });
});

describe("replayed events", () => {
  it("ignores an event whose id is not above lastId", () => {
    let state = initialJobEvents();
    state = reduceJobEvent(state, { id: 1, type: "log", data: { message: "a" } });
    state = reduceJobEvent(state, { id: 2, type: "log", data: { message: "b" } });
    const replayed = reduceJobEvent(state, { id: 1, type: "log", data: { message: "a" } });
    expect(replayed).toBe(state);
    expect(replayed.logs).toEqual(["a", "b"]);
  });
});

describe("terminal events", () => {
  const withRows = () => {
    let state = initialJobEvents();
    state = reduceJobEvent(state, {
      id: 1,
      type: "plate",
      data: { track_id: 1, text: "11ABC222", confidence: 0.9, first_frame: 1, best_frame: 1 },
    });
    return reduceJobEvent(state, { id: 2, type: "log", data: { message: "m" } });
  };

  it("done with status done finishes the stream and keeps results", () => {
    const next = reduceJobEvent(withRows(), { id: 3, type: "done", data: { status: "done" } });
    expect(next.status).toBe("done");
    expect(next.rows).toHaveLength(1);
  });

  it("error marks the stream failed with its message", () => {
    const next = reduceJobEvent(withRows(), {
      id: 3,
      type: "error",
      data: { status: "failed", message: "boom" },
    });
    expect(next.status).toBe("failed");
    expect(next.error).toBe("boom");
  });

  it("cancelled done clears partial rows and logs", () => {
    const next = reduceJobEvent(withRows(), {
      id: 3,
      type: "done",
      data: { status: "cancelled" },
    });
    expect(next.status).toBe("cancelled");
    expect(next.rows).toEqual([]);
    expect(next.logs).toEqual([]);
  });
});
