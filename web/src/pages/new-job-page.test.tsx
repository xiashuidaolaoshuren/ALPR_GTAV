import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { act, fireEvent, render, screen, within } from "@testing-library/react";
import { MemoryRouter, Route, Routes } from "react-router";
import { describe, expect, it } from "vitest";

import type { HealthReport, SettingsCatalog } from "@/api/types";
import { NewJobPage } from "@/pages/new-job-page";
import { jsonResponse, stubFetch, type FetchHandler } from "@/test/fetch";

const catalog: SettingsCatalog = {
  basic: [
    { key: "detection.confidence_threshold", type: "number", default: 0.25, minimum: 0, maximum: 1 },
    { key: "detection.iou_threshold", type: "number", default: 0.45, minimum: 0, maximum: 1 },
    { key: "tracking.ocr_interval", type: "integer", default: 30, minimum: 1, maximum: 300 },
    { key: "recognition.min_conf", type: "number", default: 0.3, minimum: 0, maximum: 1 },
  ],
  advanced: [
    { key: "recognition.regex", type: "string", default: "^\\d{2}[A-Z]{3}\\d{3}$" },
    { key: "future.setting", type: "boolean", default: true },
  ],
};

const healthyHealth: HealthReport = {
  status: "ok",
  models: { video_detector: true, image_detector: true, ocr: true },
  devices: { detection: "cuda", ocr: "cuda" },
  warnings: [],
  ffmpeg_available: true,
  busy: false,
};

function stubNewJobRoutes({
  health = healthyHealth,
  submit,
}: { health?: typeof healthyHealth; submit?: FetchHandler } = {}) {
  const routes: Record<string, FetchHandler> = {
    "GET /api/settings": () => jsonResponse(200, catalog),
    "GET /api/health": () => jsonResponse(200, health),
  };
  if (submit) routes["POST /api/jobs"] = submit;
  return stubFetch(routes);
}

function renderPage() {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  return render(
    <QueryClientProvider client={client}>
      <MemoryRouter>
        <NewJobPage />
      </MemoryRouter>
    </QueryClientProvider>,
  );
}

describe("NewJobPage settings", () => {
  it("renders the four basic controls and the advanced keys the catalog declares", async () => {
    stubNewJobRoutes();
    renderPage();

    expect(await screen.findByLabelText("Detection confidence threshold")).toBeInTheDocument();
    expect(screen.getByLabelText("Detection IOU threshold")).toBeInTheDocument();
    expect(screen.getByLabelText("OCR interval")).toBeInTheDocument();
    expect(screen.getByLabelText("Minimum OCR confidence")).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: /advanced/i }));
    expect(screen.getByLabelText("Plate regex")).toBeInTheDocument();
    // A key the catalog declares but the UI has no label for falls back to its key.
    expect(screen.getByText("future.setting")).toBeInTheDocument();
  });

  it("labels every preprocessing setting and names both boxes of a pair", async () => {
    const bool = (key: string) => ({ key, type: "boolean" as const, default: true });
    const pair = (key: string) => ({ key, type: "integer_pair" as const, default: [3, 3], length: 2 });
    const num = (key: string) => ({ key, type: "number" as const, default: 1, minimum: 0, maximum: 3 });
    const advanced = [
      bool("preprocessing.enable_enhancement"),
      { key: "preprocessing.min_width", type: "integer" as const, default: 200, minimum: 50, maximum: 1000 },
      bool("preprocessing.use_gaussian_blur"),
      pair("preprocessing.gaussian_kernel_size"),
      bool("preprocessing.use_clahe"),
      num("preprocessing.clahe_clip_limit"),
      pair("preprocessing.clahe_tile_grid_size"),
      bool("preprocessing.use_sharpening"),
      num("preprocessing.sharpen_strength"),
    ];
    stubFetch({
      "GET /api/settings": () => jsonResponse(200, { basic: catalog.basic, advanced }),
      "GET /api/health": () => jsonResponse(200, healthyHealth),
    });
    renderPage();
    await screen.findByLabelText("Detection confidence threshold");
    fireEvent.click(screen.getByRole("button", { name: /advanced/i }));

    for (const label of [
      "Enhance plate on retry",
      "Minimum plate width",
      "Gaussian blur",
      "Blur kernel size",
      "Local contrast (CLAHE)",
      "Contrast limit",
      "Contrast grid size",
      "Sharpening",
      "Sharpening strength",
    ]) {
      expect(screen.getByLabelText(label)).toBeInTheDocument();
    }
    expect(screen.getByLabelText("Blur kernel size, second value")).toBeInTheDocument();
    expect(screen.getByLabelText("Contrast grid size, second value")).toBeInTheDocument();
    expect(screen.queryByText(/^preprocessing\./)).toBeNull();
  });
});

describe("NewJobPage upload check", () => {
  it("shows the type error for an unsupported file and never uploads it", async () => {
    const calls = stubNewJobRoutes();
    renderPage();
    await screen.findByLabelText("Detection confidence threshold");

    const input = screen.getByLabelText("Choose video file") as HTMLInputElement;
    const webm = new File(["x"], "capture.webm", { type: "video/webm" });
    fireEvent.change(input, { target: { files: [webm] } });

    expect(await screen.findByText(/Unsupported file type/)).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Start job" })).toBeDisabled();
    expect(calls.filter((call) => call.method === "POST")).toEqual([]);
  });
});

describe("NewJobPage file card", () => {
  it("shows the chosen file's name and size with a Remove button, not a plain line", async () => {
    stubNewJobRoutes();
    renderPage();
    await screen.findByLabelText("Detection confidence threshold");

    const mp4 = new File(["x"], "clip.mp4", { type: "video/mp4" });
    fireEvent.change(screen.getByLabelText("Choose video file"), { target: { files: [mp4] } });

    const card = (await screen.findByText("clip.mp4")).closest("[data-file-card]") as HTMLElement;
    expect(within(card).getByText("0.0 MB")).toBeInTheDocument();
    expect(within(card).getByRole("button", { name: "Remove" })).toBeInTheDocument();
    expect(screen.queryByText(/^Selected:/)).toBeNull();
  });
});

describe("NewJobPage start helper", () => {
  it("says what to do next, or that the video stays local when ready", async () => {
    stubNewJobRoutes();
    renderPage();
    await screen.findByLabelText("Detection confidence threshold");
    expect(screen.getByText("Choose a video to start.")).toBeInTheDocument();

    fireEvent.change(screen.getByLabelText("OCR interval"), { target: { value: "0" } });
    const mp4 = new File(["x"], "clip.mp4", { type: "video/mp4" });
    fireEvent.change(screen.getByLabelText("Choose video file"), { target: { files: [mp4] } });
    expect(screen.getByText("Fix the setting marked in red to start.")).toBeInTheDocument();

    fireEvent.change(screen.getByLabelText("OCR interval"), { target: { value: "12" } });
    expect(screen.getByText("Your video stays on this machine.")).toBeInTheDocument();
  });

  it("says settings are loading after a file is chosen, then ready once they arrive", async () => {
    let resolveSettings!: (response: Response) => void;
    const settingsResponse = new Promise<Response>((resolve) => {
      resolveSettings = resolve;
    });
    stubFetch({
      "GET /api/settings": () => settingsResponse,
      "GET /api/health": () => jsonResponse(200, healthyHealth),
    });
    renderPage();

    const mp4 = new File(["x"], "clip.mp4", { type: "video/mp4" });
    fireEvent.change(screen.getByLabelText("Choose video file"), { target: { files: [mp4] } });
    const start = screen.getByRole("button", { name: "Start job" });
    expect(start).toBeDisabled();
    const helper = within(start.parentElement as HTMLElement);
    expect(helper.getByText("Loading settings before you can start.")).toBeInTheDocument();
    expect(helper.queryByText("Your video stays on this machine.")).toBeNull();

    await act(async () => {
      resolveSettings(jsonResponse(200, catalog));
    });

    expect(await helper.findByText("Your video stays on this machine.")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Start job" })).toBeEnabled();
  });

  it("says settings are unavailable when the catalog request fails", async () => {
    stubFetch({
      "GET /api/settings": () => jsonResponse(500, { detail: "settings unavailable" }),
      "GET /api/health": () => jsonResponse(200, healthyHealth),
    });
    renderPage();
    expect(await screen.findByText("Couldn't load settings from the server.")).toBeInTheDocument();

    const mp4 = new File(["x"], "clip.mp4", { type: "video/mp4" });
    fireEvent.change(screen.getByLabelText("Choose video file"), { target: { files: [mp4] } });
    const start = screen.getByRole("button", { name: "Start job" });
    expect(start).toBeDisabled();
    const helper = within(start.parentElement as HTMLElement);
    expect(helper.getByText("Settings couldn't be loaded, so Start is unavailable.")).toBeInTheDocument();
    expect(helper.queryByText("Your video stays on this machine.")).toBeNull();
  });
});

describe("NewJobPage remove", () => {
  it("clears the chosen file and disables Start again", async () => {
    stubNewJobRoutes();
    renderPage();
    await screen.findByLabelText("Detection confidence threshold");

    const mp4 = new File(["x"], "clip.mp4", { type: "video/mp4" });
    fireEvent.change(screen.getByLabelText("Choose video file"), { target: { files: [mp4] } });
    fireEvent.click(await screen.findByRole("button", { name: "Remove" }));

    expect(screen.queryByText("clip.mp4")).toBeNull();
    expect(screen.getByRole("button", { name: "Start job" })).toBeDisabled();
  });
});

describe("NewJobPage drop", () => {
  it("selects a dropped video and rejects an unsupported dropped file", async () => {
    stubNewJobRoutes();
    renderPage();
    await screen.findByLabelText("Detection confidence threshold");
    const zone = screen.getByRole("group", { name: "Source video" });

    fireEvent.drop(zone, {
      dataTransfer: { files: [new File(["x"], "clip.mp4", { type: "video/mp4" })] },
    });
    expect(await screen.findByText("clip.mp4")).toBeInTheDocument();

    fireEvent.drop(zone, {
      dataTransfer: { files: [new File(["x"], "capture.webm", { type: "video/webm" })] },
    });
    expect(await screen.findByText(/Unsupported file type/)).toBeInTheDocument();
    expect(screen.queryByText("clip.mp4")).toBeNull();
  });
});

describe("NewJobPage start", () => {
  it("explains a pending upload and restores the helper after rejection", async () => {
    let resolvePost!: (response: Response) => void;
    const postResponse = new Promise<Response>((resolve) => {
      resolvePost = resolve;
    });
    const calls = stubNewJobRoutes({ submit: () => postResponse });
    renderPage();
    await screen.findByLabelText("Detection confidence threshold");

    const mp4 = new File(["x"], "clip.mp4", { type: "video/mp4" });
    fireEvent.change(screen.getByLabelText("Choose video file"), { target: { files: [mp4] } });
    fireEvent.click(screen.getByRole("button", { name: "Start job" }));

    expect(await screen.findByText("Starting your job…")).toBeInTheDocument();
    const start = screen.getByRole("button", { name: "Start job" });
    expect(start).toBeDisabled();
    fireEvent.click(start);
    expect(calls.filter((call) => call.method === "POST")).toHaveLength(1);

    await act(async () => {
      resolvePost(jsonResponse(413, { detail: "Video exceeds 500 MB limit" }));
    });

    expect(await screen.findByText("Video exceeds 500 MB limit")).toBeInTheDocument();
    const helper = within(screen.getByRole("button", { name: "Start job" }).parentElement as HTMLElement);
    expect(helper.getByText("Your video stays on this machine.")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Start job" })).toBeEnabled();
    expect(calls.filter((call) => call.method === "POST")).toHaveLength(1);
  });

  it("posts the chosen file with only the changed settings and opens the new job", async () => {
    const calls = stubNewJobRoutes({
      submit: () => jsonResponse(202, { id: "j42" }),
    });
    const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
    render(
      <QueryClientProvider client={client}>
        <MemoryRouter initialEntries={["/"]}>
          <Routes>
            <Route path="/" element={<NewJobPage />} />
            <Route path="/jobs/:id" element={<p>Opened job page</p>} />
          </Routes>
        </MemoryRouter>
      </QueryClientProvider>,
    );
    await screen.findByLabelText("Detection confidence threshold");

    fireEvent.change(screen.getByLabelText("OCR interval"), { target: { value: "12" } });
    const mp4 = new File(["x"], "clip.mp4", { type: "video/mp4" });
    fireEvent.change(screen.getByLabelText("Choose video file"), { target: { files: [mp4] } });
    fireEvent.click(screen.getByRole("button", { name: "Start job" }));

    expect(await screen.findByText("Opened job page")).toBeInTheDocument();
    const posts = calls.filter((call) => call.method === "POST");
    expect(posts).toHaveLength(1);
    expect(posts[0].path).toBe("/api/jobs");
    const body = posts[0].init?.body as FormData;
    const uploaded = body.get("file") as File;
    expect(uploaded.name).toBe("clip.mp4");
    expect(JSON.parse(body.get("settings") as string)).toEqual({ "tracking.ocr_interval": 12 });
  });
});

describe("NewJobPage server rejection", () => {
  it("shows the server's rejection message and stays on the form", async () => {
    const calls = stubNewJobRoutes({
      submit: () => jsonResponse(413, { detail: "Video exceeds 500 MB limit" }),
    });
    renderPage();
    await screen.findByLabelText("Detection confidence threshold");

    const mp4 = new File(["x"], "clip.mp4", { type: "video/mp4" });
    fireEvent.change(screen.getByLabelText("Choose video file"), { target: { files: [mp4] } });
    fireEvent.click(screen.getByRole("button", { name: "Start job" }));

    expect(await screen.findByText("Video exceeds 500 MB limit")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Start job" })).toBeInTheDocument();
    expect(calls.filter((call) => call.method === "POST")).toHaveLength(1);
  });
});

describe("NewJobPage devices", () => {
  it("shows the devices the server reports, read-only, with its warnings", async () => {
    stubNewJobRoutes({
      health: {
        ...healthyHealth,
        devices: { detection: "cuda", ocr: "cpu" },
        warnings: ["OCR is running on the CPU; recognition will be slower."],
      },
    });
    renderPage();

    expect(await screen.findByText("Detection: cuda")).toBeInTheDocument();
    expect(screen.getByText("OCR: cpu")).toBeInTheDocument();
    expect(screen.getByText(/OCR is running on the CPU/)).toBeInTheDocument();
  });
});

describe("NewJobPage local validation", () => {
  it("blocks Start when a value is out of range and names the field", async () => {
    const calls = stubNewJobRoutes();
    renderPage();
    await screen.findByLabelText("OCR interval");

    fireEvent.change(screen.getByLabelText("OCR interval"), { target: { value: "0" } });
    const mp4 = new File(["x"], "clip.mp4", { type: "video/mp4" });
    fireEvent.change(screen.getByLabelText("Choose video file"), { target: { files: [mp4] } });
    fireEvent.click(screen.getByRole("button", { name: "Start job" }));
    await new Promise((resolve) => setTimeout(resolve, 20));

    expect(calls.filter((call) => call.method === "POST")).toEqual([]);
    expect(screen.getByText("Must be at least 1.")).toBeInTheDocument();
  });
});
