import { act, renderHook } from "@testing-library/react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import type { ReactNode } from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { useJobEvents } from "@/api/use-job-events";
import { FakeEventSource } from "@/test/fake-event-source";

function renderJobEvents(jobId = "job-1") {
  const client = new QueryClient();
  const wrapper = ({ children }: { children: ReactNode }) => (
    <QueryClientProvider client={client}>{children}</QueryClientProvider>
  );
  return {
    client,
    ...renderHook((id: string) => useJobEvents(id), { wrapper, initialProps: jobId }),
  };
}

beforeEach(() => {
  FakeEventSource.reset();
  vi.stubGlobal("EventSource", FakeEventSource);
});

afterEach(() => {
  vi.unstubAllGlobals();
});

describe("useJobEvents", () => {
  it("opens the job's event stream and applies progress events", () => {
    const { result } = renderJobEvents();
    const source = FakeEventSource.instances[0];
    expect(source.url).toBe("/api/jobs/job-1/events");

    act(() => {
      source.emit("progress", 1, { frame: 5, total: 100, fps: 12.5, phase: "processing" });
    });
    expect(result.current.progress?.frame).toBe(5);
    expect(result.current.status).toBe("streaming");
  });
});

describe("connection errors", () => {
  it("treats a data-less native error as reconnecting, not a job failure", () => {
    const { result } = renderJobEvents();
    const source = FakeEventSource.instances[0];
    act(() => {
      source.fail();
    });
    expect(result.current.status).toBe("reconnecting");
    expect(result.current.error).toBeNull();
  });

  it("treats a job error event with data as a failure", () => {
    const { result } = renderJobEvents();
    const source = FakeEventSource.instances[0];
    act(() => {
      source.emit("error", 2, { status: "failed", message: "boom" });
    });
    expect(result.current.status).toBe("failed");
    expect(result.current.error).toBe("boom");
  });
});

describe("stream lifecycle", () => {
  it("closes the stream after a terminal event", () => {
    renderJobEvents();
    const source = FakeEventSource.instances[0];
    act(() => {
      source.emit("done", 3, { status: "done" });
    });
    expect(source.closed).toBe(true);
  });

  it("invalidates the job and history queries when the job finishes", () => {
    const { client } = renderJobEvents();
    const spy = vi.spyOn(client, "invalidateQueries");
    act(() => {
      FakeEventSource.instances[0].emit("done", 3, { status: "done" });
    });
    expect(spy).toHaveBeenCalledWith({ queryKey: ["job", "job-1"] });
    expect(spy).toHaveBeenCalledWith({ queryKey: ["jobs"] });
  });

  it("closes the stream on unmount", () => {
    const { unmount } = renderJobEvents();
    const source = FakeEventSource.instances[0];
    unmount();
    expect(source.closed).toBe(true);
  });

  it("switches streams and resets state when the job id changes", () => {
    const { result, rerender } = renderJobEvents();
    act(() => {
      FakeEventSource.instances[0].emit("progress", 1, {
        frame: 5,
        total: 100,
        fps: 1,
        phase: "processing",
      });
    });
    rerender("job-2");
    expect(FakeEventSource.instances[0].closed).toBe(true);
    expect(FakeEventSource.instances[1].url).toBe("/api/jobs/job-2/events");
    expect(result.current.progress).toBeNull();
    expect(result.current.status).toBe("connecting");
  });
});

describe("reconnect", () => {
  it("does not duplicate rows when the stream replays events", () => {
    const { result } = renderJobEvents();
    const source = FakeEventSource.instances[0];
    const plate = {
      track_id: 7,
      text: "11ABC222",
      confidence: 0.6,
      first_frame: 1,
      best_frame: 1,
    };
    act(() => {
      source.emit("plate", 4, plate);
      source.fail();
    });
    act(() => {
      source.emit("plate", 4, plate);
    });
    expect(result.current.rows).toHaveLength(1);
  });

  it("returns to streaming once events arrive after a reconnect", () => {
    const { result } = renderJobEvents();
    const source = FakeEventSource.instances[0];
    act(() => {
      source.fail();
    });
    act(() => {
      source.emit("log", 5, { message: "Processing video." });
    });
    expect(result.current.status).toBe("streaming");
  });
});
