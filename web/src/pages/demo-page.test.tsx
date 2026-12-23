import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { MemoryRouter } from "react-router";
import { afterEach, describe, expect, it, vi } from "vitest";

import type { Job } from "@/api/types";
import { DemoPage } from "@/pages/demo-page";
import { jsonResponse, stubFetch } from "@/test/fetch";

afterEach(() => {
  vi.unstubAllEnvs();
});

function sample(overrides: Partial<Job>): Job {
  return {
    id: "s1",
    status: "done",
    phase: null,
    progress: { frame: 208, total: 208, fps: 5, phase: "processing" },
    settings: {},
    source_filename: "clear-day.mp4",
    video_info: { fps: 30, width: 1920, height: 1080, total_frames: 208, output: "annotated.mp4" },
    warnings: [],
    error: null,
    summary: null,
    created_at: "2026-12-23T04:21:45+00:00",
    ...overrides,
  };
}

const INDEX = [
  sample({ id: "day1", source_filename: "clear-day.mp4" }),
  sample({
    id: "night1",
    source_filename: "rainy-night.mp4",
    video_info: { fps: 30, width: 1920, height: 1080, total_frames: 180, output: "annotated.mp4" },
  }),
];

const DAY_DETAIL = sample({
  id: "day1",
  source_filename: "clear-day.mp4",
  summary: [
    { track_id: 1, text: "46AQV201", confidence: 0.9984, first_frame: 0, best_frame: 60 },
  ],
});

function renderDemo() {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  return render(
    <QueryClientProvider client={client}>
      <MemoryRouter>
        <DemoPage />
      </MemoryRouter>
    </QueryClientProvider>,
  );
}

describe("DemoPage sample chooser", () => {
  it("lists each indexed sample as a radio with its duration, first one checked", async () => {
    stubFetch({
      "GET /samples/index.json": () => jsonResponse(200, INDEX),
      "GET /samples/day1/job.json": () => jsonResponse(200, DAY_DETAIL),
    });
    renderDemo();

    const radios = await screen.findAllByRole("radio");
    expect(radios).toHaveLength(2);
    expect(screen.getByRole("radiogroup", { name: /sample clip/i })).toContainElement(radios[0]);
    expect(radios[0]).toHaveTextContent("Clear day");
    expect(radios[0]).toHaveTextContent("6.9 s");
    expect(radios[0]).toHaveAttribute("aria-checked", "true");
    expect(radios[1]).toHaveTextContent("Rainy night");
    expect(radios[1]).toHaveTextContent("6.0 s");
    expect(radios[1]).toHaveAttribute("aria-checked", "false");
  });

  it("labels the page as Preprocessed and shows the demo heading", async () => {
    stubFetch({
      "GET /samples/index.json": () => jsonResponse(200, INDEX),
      "GET /samples/day1/job.json": () => jsonResponse(200, DAY_DETAIL),
    });
    renderDemo();

    expect(
      screen.getByRole("heading", { level: 1, name: "Plate recognition on GTA V footage" }),
    ).toBeInTheDocument();
    expect(screen.getByText("Preprocessed")).toBeInTheDocument();
    await waitFor(() => expect(screen.getAllByRole("radio")).toHaveLength(2));
  });
});

describe("DemoPage results from static files", () => {
  it("fetches only the selected sample and renders its results from static paths", async () => {
    vi.stubEnv("BASE_URL", "/sub/");
    const calls = stubFetch({
      "GET /sub/samples/index.json": () => jsonResponse(200, INDEX),
      "GET /sub/samples/day1/job.json": () => jsonResponse(200, DAY_DETAIL),
    });
    renderDemo();

    expect(await screen.findByText("46AQV201")).toBeInTheDocument();
    expect(calls.map((call) => call.path)).toEqual([
      "/sub/samples/index.json",
      "/sub/samples/day1/job.json",
    ]);

    const video = document.querySelector("video");
    expect(video).toHaveAttribute("src", "/sub/samples/day1/annotated.mp4");

    fireEvent.click(screen.getByRole("button", { name: "Download" }));
    const menu = screen.getByRole("menu");
    expect(within(menu).getByRole("menuitem", { name: "Summary CSV" })).toHaveAttribute(
      "href",
      "/sub/samples/day1/summary.csv",
    );
    expect(
      within(menu).getByRole("menuitem", { name: "Detailed per-frame JSON" }),
    ).toHaveAttribute("href", "/sub/samples/day1/plates.json");
    expect(within(menu).getByRole("menuitem", { name: "Detailed per-frame CSV" })).toHaveAttribute(
      "href",
      "/sub/samples/day1/plates.csv",
    );
    expect(within(menu).getByRole("menuitem", { name: "Annotated video" })).toHaveAttribute(
      "href",
      "/sub/samples/day1/annotated.mp4",
    );
  });
});

describe("DemoPage sample switching", () => {
  it("fetches only the chosen sample and drops the previous track selection", async () => {
    const NIGHT_DETAIL = sample({
      id: "night1",
      source_filename: "rainy-night.mp4",
      video_info: { fps: 30, width: 1920, height: 1080, total_frames: 180, output: "annotated.mp4" },
      summary: [{ track_id: 1, text: "85TSV030", confidence: 0.9994, first_frame: 0, best_frame: 0 }],
    });
    const calls = stubFetch({
      "GET /samples/index.json": () => jsonResponse(200, INDEX),
      "GET /samples/day1/job.json": () => jsonResponse(200, DAY_DETAIL),
      "GET /samples/night1/job.json": () => jsonResponse(200, NIGHT_DETAIL),
    });
    renderDemo();

    await screen.findByText("46AQV201");
    fireEvent.click(screen.getByText("46AQV201").closest("tr")!);
    expect(document.querySelector('[aria-current="true"]')).not.toBeNull();

    fireEvent.click(screen.getByRole("radio", { name: /Rainy night/ }));

    expect(await screen.findByText("85TSV030")).toBeInTheDocument();
    expect(screen.queryByText("46AQV201")).not.toBeInTheDocument();
    expect(screen.getByRole("radio", { name: /Rainy night/ })).toHaveAttribute(
      "aria-checked",
      "true",
    );
    expect(screen.getByRole("radio", { name: /Clear day/ })).toHaveAttribute(
      "aria-checked",
      "false",
    );
    expect(document.querySelector('[aria-current="true"]')).toBeNull();
    expect(calls.map((call) => call.path)).toEqual([
      "/samples/index.json",
      "/samples/day1/job.json",
      "/samples/night1/job.json",
    ]);
  });
});

describe("DemoPage keyboard selection", () => {
  it("moves the choice with arrow keys, wrapping, and keeps one tab stop", async () => {
    const NIGHT_DETAIL = sample({
      id: "night1",
      source_filename: "rainy-night.mp4",
      video_info: { fps: 30, width: 1920, height: 1080, total_frames: 180, output: "annotated.mp4" },
      summary: [{ track_id: 1, text: "85TSV030", confidence: 0.9994, first_frame: 0, best_frame: 0 }],
    });
    stubFetch({
      "GET /samples/index.json": () => jsonResponse(200, INDEX),
      "GET /samples/day1/job.json": () => jsonResponse(200, DAY_DETAIL),
      "GET /samples/night1/job.json": () => jsonResponse(200, NIGHT_DETAIL),
    });
    renderDemo();

    const [clear, rainy] = await screen.findAllByRole("radio");
    await screen.findByText("46AQV201");
    expect(clear).toHaveAttribute("tabindex", "0");
    expect(rainy).toHaveAttribute("tabindex", "-1");

    clear.focus();
    fireEvent.keyDown(clear, { key: "ArrowRight" });
    expect(rainy).toHaveAttribute("aria-checked", "true");
    expect(rainy).toHaveFocus();
    expect(clear).toHaveAttribute("tabindex", "-1");
    expect(rainy).toHaveAttribute("tabindex", "0");
    expect(await screen.findByText("85TSV030")).toBeInTheDocument();

    fireEvent.keyDown(rainy, { key: "ArrowRight" });
    expect(clear).toHaveAttribute("aria-checked", "true");
    expect(clear).toHaveFocus();

    fireEvent.keyDown(clear, { key: "ArrowLeft" });
    expect(rainy).toHaveAttribute("aria-checked", "true");
    expect(rainy).toHaveFocus();
  });
});

describe("DemoPage states", () => {
  it("shows a loading message while the sample index is pending", () => {
    stubFetch({ "GET /samples/index.json": () => new Promise<Response>(() => {}) });
    renderDemo();

    expect(screen.getByRole("status")).toHaveTextContent("Loading samples…");
  });

  it("shows a readable error when the sample index cannot be loaded", async () => {
    stubFetch({ "GET /samples/index.json": () => jsonResponse(404, { detail: "Not Found" }) });
    renderDemo();

    expect(await screen.findByRole("alert")).toHaveTextContent(
      "Could not load the demo samples: Not Found",
    );
    expect(screen.queryByRole("radio")).not.toBeInTheDocument();
  });

  it("shows an empty message when the index lists no samples", async () => {
    stubFetch({ "GET /samples/index.json": () => jsonResponse(200, []) });
    renderDemo();

    expect(await screen.findByText("No demo samples are available.")).toBeInTheDocument();
  });

  it("keeps the chooser and reports an error when the selected sample fails to load", async () => {
    stubFetch({
      "GET /samples/index.json": () => jsonResponse(200, INDEX),
      "GET /samples/day1/job.json": () => jsonResponse(500, { detail: "Sample file missing" }),
    });
    renderDemo();

    expect(await screen.findByRole("alert")).toHaveTextContent(
      "Could not load this sample: Sample file missing",
    );
    expect(screen.getAllByRole("radio")).toHaveLength(2);
  });
});
