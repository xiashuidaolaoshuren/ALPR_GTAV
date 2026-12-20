import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { MemoryRouter } from "react-router";
import { describe, expect, it } from "vitest";

import type { Job } from "@/api/types";
import { HistoryPage } from "@/pages/history-page";
import { jsonResponse, stubFetch } from "@/test/fetch";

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

function renderHistory() {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  return render(
    <QueryClientProvider client={client}>
      <MemoryRouter initialEntries={["/history"]}>
        <HistoryPage />
      </MemoryRouter>
    </QueryClientProvider>,
  );
}

describe("HistoryPage list", () => {
  it("lists jobs in the order the server returns them, with an Open link to each job", async () => {
    stubFetch({
      "GET /api/jobs": () =>
        jsonResponse(200, [
          job({ id: "new1", source_filename: "newer.mp4", status: "done" }),
          job({ id: "old1", source_filename: "older.mp4", status: "failed", error: "bad" }),
        ]),
    });
    renderHistory();

    await screen.findByText("newer.mp4");
    const rows = screen.getAllByRole("row");
    // rows[0] is the header row
    expect(within(rows[1]).getByText("newer.mp4")).toBeInTheDocument();
    expect(within(rows[2]).getByText("older.mp4")).toBeInTheDocument();
    expect(within(rows[1]).getByText("Done")).toBeInTheDocument();
    expect(within(rows[2]).getByText("Failed")).toBeInTheDocument();
    expect(within(rows[1]).getByRole("link", { name: /open newer\.mp4/i })).toHaveAttribute(
      "href",
      "/jobs/new1",
    );
  });
});

describe("HistoryPage status badges", () => {
  it("shows each row's status as a toned badge", async () => {
    stubFetch({
      "GET /api/jobs": () =>
        jsonResponse(200, [
          job({ id: "d1", source_filename: "done.mp4", status: "done" }),
          job({ id: "f1", source_filename: "failed.mp4", status: "failed", error: "bad" }),
        ]),
    });
    renderHistory();

    await screen.findByText("done.mp4");
    const rows = screen.getAllByRole("row");
    expect(within(rows[1]).getByText("Done").closest("[data-tone]")).toHaveAttribute(
      "data-tone",
      "ok",
    );
    expect(within(rows[2]).getByText("Failed").closest("[data-tone]")).toHaveAttribute(
      "data-tone",
      "danger",
    );
  });
});

describe("HistoryPage delete availability", () => {
  it("disables delete for queued and running jobs and says why", async () => {
    stubFetch({
      "GET /api/jobs": () =>
        jsonResponse(200, [
          job({ id: "q1", source_filename: "queued.mp4", status: "queued", progress: null }),
          job({ id: "r1", source_filename: "running.mp4", status: "running", phase: "processing" }),
          job({ id: "d1", source_filename: "done.mp4", status: "done" }),
        ]),
    });
    renderHistory();

    await screen.findByText("queued.mp4");
    expect(screen.getByRole("button", { name: /delete queued\.mp4/i })).toBeDisabled();
    expect(screen.getByRole("button", { name: /delete running\.mp4/i })).toBeDisabled();
    expect(screen.getByRole("button", { name: /delete done\.mp4/i })).toBeEnabled();
    expect(screen.getByText(/queued jobs can't be deleted/i)).toBeInTheDocument();
    expect(screen.getByText(/running jobs can't be deleted/i)).toBeInTheDocument();
  });
});

describe("HistoryPage delete confirmation", () => {
  it("asks for confirmation, deletes the job and refreshes the list", async () => {
    let jobs = [
      job({ id: "d1", source_filename: "done.mp4" }),
      job({ id: "d2", source_filename: "keep.mp4" }),
    ];
    const calls = stubFetch({
      "GET /api/jobs": () => jsonResponse(200, jobs),
      "DELETE /api/jobs/d1": () => {
        jobs = jobs.filter((item) => item.id !== "d1");
        return new Response(null, { status: 204 });
      },
    });
    renderHistory();

    fireEvent.click(await screen.findByRole("button", { name: /delete done\.mp4/i }));

    const dialog = screen.getByRole("alertdialog", { name: /delete this job/i });
    expect(within(dialog).getByText(/done\.mp4/)).toBeInTheDocument();
    fireEvent.click(within(dialog).getByRole("button", { name: /delete job/i }));

    await waitFor(() => expect(screen.queryByText("done.mp4")).toBeNull());
    const deletes = calls.filter((call) => call.method === "DELETE");
    expect(deletes).toHaveLength(1);
    expect(deletes[0].path).toBe("/api/jobs/d1");
    expect(screen.getByText("keep.mp4")).toBeInTheDocument();
  });

  it("closes without deleting when the user cancels", async () => {
    const calls = stubFetch({
      "GET /api/jobs": () => jsonResponse(200, [job({ id: "d1", source_filename: "done.mp4" })]),
    });
    renderHistory();

    fireEvent.click(await screen.findByRole("button", { name: /delete done\.mp4/i }));
    fireEvent.click(screen.getByRole("button", { name: /^cancel$/i }));

    expect(screen.queryByRole("alertdialog")).toBeNull();
    expect(calls.filter((call) => call.method === "DELETE")).toEqual([]);
  });

  it("moves focus into the confirmation and back to the row's delete button on cancel", async () => {
    stubFetch({
      "GET /api/jobs": () => jsonResponse(200, [job({ id: "d1", source_filename: "done.mp4" })]),
    });
    renderHistory();

    const trigger = await screen.findByRole("button", { name: /delete done\.mp4/i });
    fireEvent.click(trigger);
    expect(screen.getByRole("button", { name: /^cancel$/i })).toHaveFocus();

    fireEvent.click(screen.getByRole("button", { name: /^cancel$/i }));
    expect(trigger).toHaveFocus();
  });

  it("closes the confirmation on Escape without deleting", async () => {
    const calls = stubFetch({
      "GET /api/jobs": () => jsonResponse(200, [job({ id: "d1", source_filename: "done.mp4" })]),
    });
    renderHistory();

    fireEvent.click(await screen.findByRole("button", { name: /delete done\.mp4/i }));
    expect(screen.getByRole("alertdialog")).toBeInTheDocument();

    fireEvent.keyDown(document, { key: "Escape" });

    expect(screen.queryByRole("alertdialog")).toBeNull();
    expect(calls.filter((call) => call.method === "DELETE")).toEqual([]);
  });

  it("shows the server message when delete is refused", async () => {
    const calls = stubFetch({
      "GET /api/jobs": () => jsonResponse(200, [job({ id: "d1", source_filename: "done.mp4" })]),
      "DELETE /api/jobs/d1": () => jsonResponse(409, { detail: "Job is still running" }),
    });
    renderHistory();

    fireEvent.click(await screen.findByRole("button", { name: /delete done\.mp4/i }));
    fireEvent.click(screen.getByRole("button", { name: /delete job/i }));

    expect(await screen.findByRole("alert")).toHaveTextContent("Job is still running");
    expect(calls.filter((call) => call.method === "DELETE")).toHaveLength(1);
  });
});

describe("HistoryPage cancelled jobs", () => {
  it("shows a cancelled job's status and progress only", async () => {
    stubFetch({
      "GET /api/jobs": () =>
        jsonResponse(200, [
          job({
            id: "c1",
            source_filename: "stopped.mp4",
            status: "cancelled",
            progress: { frame: 40, total: 100, fps: 28, phase: "processing" },
          }),
        ]),
    });
    renderHistory();

    await screen.findByText("stopped.mp4");
    expect(screen.getByText("Cancelled")).toBeInTheDocument();
    expect(screen.getByText("40%")).toBeInTheDocument();
    expect(screen.queryByText(/tracks/i)).toBeNull();
  });
});

describe("HistoryPage states", () => {
  it("shows a loading status while the job list is fetching", () => {
    stubFetch({
      "GET /api/jobs": () => new Promise<Response>(() => {}),
    });
    renderHistory();
    expect(screen.getByRole("status")).toHaveTextContent(/loading jobs/i);
  });

  it("shows the server message when the job list cannot be loaded", async () => {
    stubFetch({
      "GET /api/jobs": () => jsonResponse(500, { detail: "history unavailable" }),
    });
    renderHistory();
    expect(await screen.findByRole("alert")).toHaveTextContent("history unavailable");
  });

  it("shows an empty state with a New job link when there are no jobs", async () => {
    stubFetch({
      "GET /api/jobs": () => jsonResponse(200, []),
    });
    renderHistory();
    expect(await screen.findByText("No jobs yet")).toBeInTheDocument();
    const emptyCard = screen.getByText("No jobs yet").closest(".hx-empty") as HTMLElement;
    expect(within(emptyCard).getByRole("link", { name: /new job/i })).toHaveAttribute("href", "/");
  });
});

describe("HistoryPage header", () => {
  it("offers a New job link in the page head when jobs exist", async () => {
    stubFetch({
      "GET /api/jobs": () => jsonResponse(200, [job({ id: "d1", source_filename: "done.mp4" })]),
    });
    renderHistory();

    await screen.findByText("done.mp4");
    expect(screen.getByRole("link", { name: "New job" })).toHaveAttribute("href", "/");
  });
});
