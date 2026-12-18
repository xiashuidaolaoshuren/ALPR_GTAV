import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { act, fireEvent, render, screen } from "@testing-library/react";
import { MemoryRouter, Route, Routes } from "react-router";
import { beforeEach, describe, expect, it, vi } from "vitest";

import { api, ApiError } from "@/api/client";
import type { Job } from "@/api/types";
import { JobPage } from "@/pages/job-page";
import { FakeEventSource } from "@/test/fake-event-source";

vi.mock("@/api/client", async (importOriginal) => {
  const actual = await importOriginal<typeof import("@/api/client")>();
  return {
    ...actual,
    api: { ...actual.api, getJob: vi.fn(), cancelJob: vi.fn() },
  };
});

function runningJob(overrides: Partial<Job> = {}): Job {
  return {
    id: "j1",
    status: "running",
    phase: "processing",
    progress: { frame: 50, total: 100, fps: 28.4, phase: "processing" },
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

function renderJob() {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  return render(
    <QueryClientProvider client={client}>
      <MemoryRouter initialEntries={["/jobs/j1"]}>
        <Routes>
          <Route path="/jobs/:id" element={<JobPage />} />
        </Routes>
      </MemoryRouter>
    </QueryClientProvider>,
  );
}

describe("JobPage running", () => {
  beforeEach(() => {
    FakeEventSource.reset();
    vi.stubGlobal("EventSource", FakeEventSource);
    vi.mocked(api.getJob).mockResolvedValue(runningJob());
  });

  it("shows progress, speed, recognized rows, and log lines from the event stream", async () => {
    renderJob();
    expect(await screen.findByText("50.0%")).toBeInTheDocument();
    expect(screen.getByText("28.4 fps")).toBeInTheDocument();

    const stream = FakeEventSource.instances[0];
    act(() => {
      stream.emit("plate", 1, {
        track_id: 3,
        text: "48KTR219",
        confidence: 0.97,
        first_frame: 10,
        best_frame: 12,
      });
      stream.emit("log", 2, { message: "track 3 opened" });
    });
    expect(await screen.findByText("48KTR219")).toBeInTheDocument();
    expect(screen.getByText("track 3 opened")).toBeInTheDocument();

    // A better reading for the same track updates its row instead of adding one.
    act(() => {
      stream.emit("plate", 3, {
        track_id: 3,
        text: "48KTR218",
        confidence: 0.99,
        first_frame: 10,
        best_frame: 14,
      });
    });
    expect(await screen.findByText("48KTR218")).toBeInTheDocument();
    expect(screen.queryByText("48KTR219")).not.toBeInTheDocument();
  });
});

describe("JobPage header status", () => {
  beforeEach(() => {
    FakeEventSource.reset();
    vi.stubGlobal("EventSource", FakeEventSource);
  });

  it("shows the job's status as a toned badge beside the title", async () => {
    vi.mocked(api.getJob).mockResolvedValue(runningJob());
    renderJob();

    const badge = (await screen.findByText("Running")).closest("[data-tone]");
    expect(badge).toHaveAttribute("data-tone", "info");
    expect(screen.getByRole("heading", { level: 1, name: "clip.mp4" })).toBeInTheDocument();
  });

  it("shows the job id and submitted time under the title", async () => {
    vi.mocked(api.getJob).mockResolvedValue(runningJob());
    renderJob();

    expect(await screen.findByText("j1 · submitted 2026-12-17 09:30 UTC")).toBeInTheDocument();
  });
});

describe("JobPage cancel availability", () => {
  beforeEach(() => {
    FakeEventSource.reset();
    vi.stubGlobal("EventSource", FakeEventSource);
  });

  it.each([
    ["done", { status: "done" as const, phase: null }],
    ["failed", { status: "failed" as const, phase: null, error: "boom" }],
    ["cancelled", { status: "cancelled" as const, phase: null }],
  ])("offers no Cancel button once the job is %s", async (_label, overrides) => {
    vi.mocked(api.getJob).mockResolvedValue(runningJob(overrides));
    renderJob();

    await screen.findByRole("heading", { level: 1, name: "clip.mp4" });
    expect(screen.queryByRole("button", { name: "Cancel job" })).toBeNull();
  });
});

describe("JobPage done stats", () => {
  beforeEach(() => {
    FakeEventSource.reset();
    vi.stubGlobal("EventSource", FakeEventSource);
  });

  it("shows tracks, frames and video length for a finished job instead of the progress block", async () => {
    vi.mocked(api.getJob).mockResolvedValue(
      runningJob({
        status: "done",
        phase: null,
        progress: { frame: 300, total: 300, fps: 30, phase: "processing" },
        video_info: { fps: 30, width: 1280, height: 720, total_frames: 300, output: "annotated.mp4" },
        summary: [{ track_id: 3, text: "48KTR219", confidence: 0.97, first_frame: 10, best_frame: 12 }],
      }),
    );
    renderJob();

    expect(await screen.findByText("Tracks recognized")).toBeInTheDocument();
    expect(screen.getByText("Frames processed")).toBeInTheDocument();
    expect(screen.getByText("Video length")).toBeInTheDocument();
    expect(screen.getByText("00:10")).toBeInTheDocument();
    expect(screen.queryByText("100.0%")).toBeNull();
  });
});

describe("JobPage progress bar", () => {
  beforeEach(() => {
    FakeEventSource.reset();
    vi.stubGlobal("EventSource", FakeEventSource);
  });

  it("exposes the running percentage as a progress bar value", async () => {
    vi.mocked(api.getJob).mockResolvedValue(runningJob());
    renderJob();

    const bar = await screen.findByRole("progressbar", { name: /job progress/i });
    expect(bar).toHaveAttribute("aria-valuenow", "50");
    expect(bar).toHaveAttribute("aria-valuemin", "0");
    expect(bar).toHaveAttribute("aria-valuemax", "100");
  });
});

describe("JobPage finalizing", () => {
  beforeEach(() => {
    FakeEventSource.reset();
    vi.stubGlobal("EventSource", FakeEventSource);
    vi.mocked(api.getJob).mockResolvedValue(
      runningJob({
        phase: "finalizing",
        progress: { frame: 100, total: 100, fps: 28.4, phase: "finalizing" },
      }),
    );
  });

  it("shows a distinct finalizing state, disables cancel, and offers no downloads", async () => {
    renderJob();

    expect(await screen.findByText("Finalizing video and exports")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Cancel job" })).toBeDisabled();
    expect(screen.queryByRole("link", { name: /download/i })).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: /download/i })).not.toBeInTheDocument();
  });
});

describe("JobPage cancel", () => {
  beforeEach(() => {
    FakeEventSource.reset();
    vi.stubGlobal("EventSource", FakeEventSource);
    vi.mocked(api.getJob).mockResolvedValue(runningJob());
    vi.mocked(api.cancelJob).mockReset();
    vi.mocked(api.cancelJob).mockResolvedValue(runningJob({ status: "cancelled", phase: null }));
  });

  it("asks before cancelling, warns that partial results are discarded, and cancels on confirm", async () => {
    renderJob();
    fireEvent.click(await screen.findByRole("button", { name: "Cancel job" }));

    const dialog = screen.getByRole("alertdialog");
    expect(dialog).toHaveTextContent(/partial results.*discarded/i);
    expect(api.cancelJob).not.toHaveBeenCalled();

    fireEvent.click(screen.getByRole("button", { name: "Discard and cancel" }));
    await vi.waitFor(() => expect(api.cancelJob).toHaveBeenCalledWith("j1"));
  });

  it("keeps the job running when the user backs out", async () => {
    renderJob();
    fireEvent.click(await screen.findByRole("button", { name: "Cancel job" }));
    fireEvent.click(screen.getByRole("button", { name: "Keep running" }));

    expect(screen.queryByRole("alertdialog")).not.toBeInTheDocument();
    expect(api.cancelJob).not.toHaveBeenCalled();
  });
});

describe("JobPage cancel rejected", () => {
  it("shows the server's 409 message when cancel loses the race to finalizing", async () => {
    FakeEventSource.reset();
    vi.stubGlobal("EventSource", FakeEventSource);
    vi.mocked(api.getJob).mockResolvedValue(runningJob());
    vi.mocked(api.cancelJob).mockReset();
    vi.mocked(api.cancelJob).mockRejectedValue(new ApiError(409, "Job is finalizing and can't be cancelled"));

    renderJob();
    fireEvent.click(await screen.findByRole("button", { name: "Cancel job" }));
    fireEvent.click(screen.getByRole("button", { name: "Discard and cancel" }));

    expect(await screen.findByText("Job is finalizing and can't be cancelled")).toBeInTheDocument();
  });
});

describe("JobPage terminal and queued states", () => {
  beforeEach(() => {
    FakeEventSource.reset();
    vi.stubGlobal("EventSource", FakeEventSource);
  });

  it("shows a queued job as queued with cancel available", async () => {
    vi.mocked(api.getJob).mockResolvedValue(
      runningJob({ status: "queued", phase: null, progress: null }),
    );
    renderJob();

    expect(await screen.findByText("Queued")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Cancel job" })).toBeEnabled();
  });

  it("shows a failed job's stored error and no track rows", async () => {
    vi.mocked(api.getJob).mockResolvedValue(
      runningJob({ status: "failed", phase: null, error: "Server restarted while this job was running" }),
    );
    renderJob();

    expect(await screen.findByText("Server restarted while this job was running")).toBeInTheDocument();
    expect(screen.queryByRole("table")).not.toBeInTheDocument();
  });

  it("shows a cancelled job as cancelled with status and progress only", async () => {
    vi.mocked(api.getJob).mockResolvedValue(
      runningJob({ status: "cancelled", phase: null }),
    );
    renderJob();

    expect(await screen.findByText("Cancelled")).toBeInTheDocument();
    expect(screen.getByText("50.0%")).toBeInTheDocument();
    expect(screen.queryByRole("table")).not.toBeInTheDocument();
  });
});

describe("JobPage done", () => {
  it("renders the shared results view with the stored summary when the job is done", async () => {
    FakeEventSource.reset();
    vi.stubGlobal("EventSource", FakeEventSource);
    vi.mocked(api.getJob).mockResolvedValue(
      runningJob({
        status: "done",
        phase: null,
        summary: [
          { track_id: 3, text: "48KTR219", confidence: 0.97, first_frame: 10, best_frame: 12 },
        ],
      }),
    );
    renderJob();

    expect(await screen.findByRole("heading", { name: "Results" })).toBeInTheDocument();
    expect(screen.getByText("48KTR219")).toBeInTheDocument();
    expect(screen.queryByText("Results view arrives in a later step.")).toBeNull();
  });
});
