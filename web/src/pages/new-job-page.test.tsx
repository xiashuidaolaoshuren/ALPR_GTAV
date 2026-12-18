import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { fireEvent, render, screen, within } from "@testing-library/react";
import { MemoryRouter, Route, Routes } from "react-router";
import { beforeEach, describe, expect, it, vi } from "vitest";

import { api, ApiError } from "@/api/client";
import type { SettingsCatalog } from "@/api/types";
import { NewJobPage } from "@/pages/new-job-page";

vi.mock("@/api/client", async (importOriginal) => {
  const actual = await importOriginal<typeof import("@/api/client")>();
  return {
    ...actual,
    api: {
      ...actual.api,
      settings: vi.fn(),
      health: vi.fn(),
      submitJob: vi.fn(),
    },
  };
});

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
  beforeEach(() => {
    vi.mocked(api.settings).mockResolvedValue(catalog);
    vi.mocked(api.health).mockResolvedValue({
      status: "ok",
      models: { video_detector: true, image_detector: true, ocr: true },
      devices: { detection: "cuda", ocr: "cuda" },
      warnings: [],
      ffmpeg_available: true,
      busy: false,
    });
  });

  it("renders the four basic controls and the advanced keys the catalog declares", async () => {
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
});

describe("NewJobPage upload check", () => {
  beforeEach(() => {
    vi.mocked(api.settings).mockResolvedValue(catalog);
    vi.mocked(api.health).mockResolvedValue({
      status: "ok",
      models: { video_detector: true, image_detector: true, ocr: true },
      devices: { detection: "cuda", ocr: "cuda" },
      warnings: [],
      ffmpeg_available: true,
      busy: false,
    });
    vi.mocked(api.submitJob).mockClear();
  });

  it("shows the type error for an unsupported file and never uploads it", async () => {
    renderPage();
    await screen.findByLabelText("Detection confidence threshold");

    const input = screen.getByLabelText("Choose video file") as HTMLInputElement;
    const webm = new File(["x"], "capture.webm", { type: "video/webm" });
    fireEvent.change(input, { target: { files: [webm] } });

    expect(await screen.findByText(/Unsupported file type/)).toBeInTheDocument();
    expect(api.submitJob).not.toHaveBeenCalled();
  });
});

describe("NewJobPage file card", () => {
  beforeEach(() => {
    vi.mocked(api.settings).mockResolvedValue(catalog);
    vi.mocked(api.health).mockResolvedValue({
      status: "ok",
      models: { video_detector: true, image_detector: true, ocr: true },
      devices: { detection: "cuda", ocr: "cuda" },
      warnings: [],
      ffmpeg_available: true,
      busy: false,
    });
  });

  it("shows the chosen file's name and size with a Remove button, not a plain line", async () => {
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
  beforeEach(() => {
    vi.mocked(api.settings).mockResolvedValue(catalog);
    vi.mocked(api.health).mockResolvedValue({
      status: "ok",
      models: { video_detector: true, image_detector: true, ocr: true },
      devices: { detection: "cuda", ocr: "cuda" },
      warnings: [],
      ffmpeg_available: true,
      busy: false,
    });
  });

  it("says what to do next, or that the video stays local when ready", async () => {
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
});

describe("NewJobPage remove", () => {
  beforeEach(() => {
    vi.mocked(api.settings).mockResolvedValue(catalog);
    vi.mocked(api.health).mockResolvedValue({
      status: "ok",
      models: { video_detector: true, image_detector: true, ocr: true },
      devices: { detection: "cuda", ocr: "cuda" },
      warnings: [],
      ffmpeg_available: true,
      busy: false,
    });
  });

  it("clears the chosen file and disables Start again", async () => {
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
  beforeEach(() => {
    vi.mocked(api.settings).mockResolvedValue(catalog);
    vi.mocked(api.health).mockResolvedValue({
      status: "ok",
      models: { video_detector: true, image_detector: true, ocr: true },
      devices: { detection: "cuda", ocr: "cuda" },
      warnings: [],
      ffmpeg_available: true,
      busy: false,
    });
  });

  it("selects a dropped video and rejects an unsupported dropped file", async () => {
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
  beforeEach(() => {
    vi.mocked(api.settings).mockResolvedValue(catalog);
    vi.mocked(api.health).mockResolvedValue({
      status: "ok",
      models: { video_detector: true, image_detector: true, ocr: true },
      devices: { detection: "cuda", ocr: "cuda" },
      warnings: [],
      ffmpeg_available: true,
      busy: false,
    });
    vi.mocked(api.submitJob).mockReset();
    vi.mocked(api.submitJob).mockResolvedValue({ id: "j42" } as never);
  });

  it("posts the chosen file with only the changed settings and opens the new job", async () => {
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
    expect(api.submitJob).toHaveBeenCalledWith(mp4, { "tracking.ocr_interval": 12 });
  });
});

describe("NewJobPage server rejection", () => {
  it("shows the server's rejection message and stays on the form", async () => {
    vi.mocked(api.settings).mockResolvedValue(catalog);
    vi.mocked(api.health).mockResolvedValue({
      status: "ok",
      models: { video_detector: true, image_detector: true, ocr: true },
      devices: { detection: "cuda", ocr: "cuda" },
      warnings: [],
      ffmpeg_available: true,
      busy: false,
    });
    vi.mocked(api.submitJob).mockRejectedValue(
      new ApiError(413, "Video exceeds 500 MB limit"),
    );
    renderPage();
    await screen.findByLabelText("Detection confidence threshold");

    const mp4 = new File(["x"], "clip.mp4", { type: "video/mp4" });
    fireEvent.change(screen.getByLabelText("Choose video file"), { target: { files: [mp4] } });
    fireEvent.click(screen.getByRole("button", { name: "Start job" }));

    expect(await screen.findByText("Video exceeds 500 MB limit")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Start job" })).toBeInTheDocument();
  });
});

describe("NewJobPage devices", () => {
  it("shows the devices the server reports, read-only, with its warnings", async () => {
    vi.mocked(api.settings).mockResolvedValue(catalog);
    vi.mocked(api.health).mockResolvedValue({
      status: "ok",
      models: { video_detector: true, image_detector: true, ocr: true },
      devices: { detection: "cuda", ocr: "cpu" },
      warnings: ["OCR is running on the CPU; recognition will be slower."],
      ffmpeg_available: true,
      busy: false,
    });
    renderPage();

    expect(await screen.findByText("Detection: cuda")).toBeInTheDocument();
    expect(screen.getByText("OCR: cpu")).toBeInTheDocument();
    expect(screen.getByText(/OCR is running on the CPU/)).toBeInTheDocument();
  });
});

describe("NewJobPage local validation", () => {
  it("blocks Start when a value is out of range and names the field", async () => {
    vi.mocked(api.settings).mockResolvedValue(catalog);
    vi.mocked(api.health).mockResolvedValue({
      status: "ok",
      models: { video_detector: true, image_detector: true, ocr: true },
      devices: { detection: "cuda", ocr: "cuda" },
      warnings: [],
      ffmpeg_available: true,
      busy: false,
    });
    vi.mocked(api.submitJob).mockClear();
    renderPage();
    await screen.findByLabelText("OCR interval");

    fireEvent.change(screen.getByLabelText("OCR interval"), { target: { value: "0" } });
    const mp4 = new File(["x"], "clip.mp4", { type: "video/mp4" });
    fireEvent.change(screen.getByLabelText("Choose video file"), { target: { files: [mp4] } });
    fireEvent.click(screen.getByRole("button", { name: "Start job" }));
    await new Promise((resolve) => setTimeout(resolve, 20));

    expect(api.submitJob).not.toHaveBeenCalled();
    expect(screen.getByText("Must be at least 1.")).toBeInTheDocument();
  });
});
