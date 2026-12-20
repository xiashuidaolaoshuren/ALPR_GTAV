import { fireEvent, render, screen, within } from "@testing-library/react";
import { describe, expect, it } from "vitest";

import type { Job, TrackSummary } from "@/api/types";
import { ResultsView } from "@/components/results/results-view";
import { apiSource, staticSource, type ResultsSource } from "@/components/results/results-source";

function source(summary: TrackSummary[], overrides: Partial<Job> = {}): ResultsSource {
  const job: Job = {
    id: "j1",
    status: "done",
    phase: null,
    progress: { frame: 300, total: 300, fps: 30, phase: "processing" },
    settings: {},
    source_filename: "clip.mp4",
    video_info: { fps: 30, width: 1280, height: 720, total_frames: 300, output: "annotated.mp4" },
    warnings: [],
    error: null,
    summary,
    created_at: "2026-12-17T09:30:00+00:00",
    ...overrides,
  };
  return {
    job,
    urls: {
      video: "/api/jobs/j1/video",
      summaryCsv: "/api/jobs/j1/summary.csv",
      platesJson: "/api/jobs/j1/plates.json",
      platesCsv: "/api/jobs/j1/plates.csv",
    },
  };
}

const TRACKS: TrackSummary[] = [
  { track_id: 1, text: "48KTR219", confidence: 0.97, first_frame: 0, best_frame: 30 },
  { track_id: 2, text: "12ABC345", confidence: 0.88, first_frame: 60, best_frame: 150 },
];

describe("ResultsView table and seek", () => {
  it("selects a row and seeks the video to its best reading", () => {
    const { container } = render(<ResultsView source={source(TRACKS)} />);
    const video = container.querySelector("video");
    expect(video).not.toBeNull();

    fireEvent.click(screen.getByRole("row", { name: /12ABC345/ }));

    expect(screen.getByRole("row", { name: /12ABC345/ })).toHaveAttribute("aria-current", "true");
    expect(video!.currentTime).toBe(5);
  });

  it("moves the selection with the arrow keys", () => {
    render(<ResultsView source={source(TRACKS)} />);
    const first = screen.getByRole("row", { name: /48KTR219/ });
    first.focus();

    fireEvent.keyDown(first, { key: "ArrowDown" });

    const second = screen.getByRole("row", { name: /12ABC345/ });
    expect(second).toHaveAttribute("aria-current", "true");
    expect(second).toHaveFocus();
    expect(within(second).getByText("#2")).toBeInTheDocument();
  });
});

describe("ResultsView with no recognized tracks", () => {
  it("shows an empty state, not an error", () => {
    render(<ResultsView source={source([])} />);

    expect(screen.getByText("No plates recognized")).toBeInTheDocument();
    expect(screen.getByText("0 tracks")).toBeInTheDocument();
    expect(screen.queryByRole("alert")).toBeNull();
  });
});

describe("ResultsView downloads", () => {
  it("links the summary, detailed and video downloads to the job's files", () => {
    render(<ResultsView source={source(TRACKS)} />);

    fireEvent.click(screen.getByRole("button", { name: /download/i }));

    expect(screen.getByRole("menuitem", { name: /summary csv/i })).toHaveAttribute(
      "href",
      "/api/jobs/j1/summary.csv",
    );
    expect(screen.getByRole("menuitem", { name: /detailed.*json/i })).toHaveAttribute(
      "href",
      "/api/jobs/j1/plates.json",
    );
    expect(screen.getByRole("menuitem", { name: /detailed.*csv/i })).toHaveAttribute(
      "href",
      "/api/jobs/j1/plates.csv",
    );
    expect(screen.getByRole("menuitem", { name: /annotated video/i })).toHaveAttribute(
      "href",
      "/api/jobs/j1/video",
    );
    expect(screen.getByRole("menuitem", { name: /annotated video/i })).toHaveAttribute(
      "download",
      "annotated.mp4",
    );
  });

  it("names the API video download after the recorded output format", () => {
    const baseJob = source(TRACKS).job;
    const avi = render(
      <ResultsView
        source={apiSource({
          ...baseJob,
          video_info: { fps: 30, width: 1280, height: 720, total_frames: 300, output: "annotated.avi" },
          warnings: ["Video may not play in browsers; download it to view."],
        })}
      />,
    );
    fireEvent.click(screen.getByRole("button", { name: /download/i }));
    const aviVideo = screen.getByRole("menuitem", { name: /annotated video/i });
    expect(aviVideo).toHaveAttribute("href", "/api/jobs/j1/video");
    expect(aviVideo).toHaveAttribute("download", "annotated.avi");
    avi.unmount();

    render(
      <ResultsView
        source={apiSource({
          ...baseJob,
          video_info: { fps: 30, width: 1280, height: 720, total_frames: 300, output: "annotated.avi" },
        })}
      />,
    );
    fireEvent.click(screen.getByRole("button", { name: /download/i }));
    expect(screen.getByRole("menuitem", { name: /annotated video/i })).toHaveAttribute(
      "download",
      "annotated.avi",
    );
  });

  it("disables the video download when the job has no video", () => {
    render(
      <ResultsView
        source={source(TRACKS, { video_info: { fps: 30, width: 1, height: 1, total_frames: 1, output: null } })}
      />,
    );

    fireEvent.click(screen.getByRole("button", { name: /download/i }));

    const video = screen.getByRole("menuitem", { name: /annotated video/i });
    expect(video).toHaveAttribute("aria-disabled", "true");
    expect(video).not.toHaveAttribute("href");
    expect(video).not.toHaveAttribute("download");
  });
});

describe("ResultsView browser playback warning", () => {
  const browserWarning: Partial<Job> = {
    warnings: ["Video may not play in browsers; download it to view."],
  };

  it("covers the player with a veil until the user tries playing anyway", () => {
    const { container } = render(<ResultsView source={source(TRACKS, browserWarning)} />);

    expect(screen.getByText(/may not play in your browser/i)).toBeInTheDocument();
    expect(container.querySelector("video")).not.toBeNull();

    fireEvent.click(screen.getByRole("button", { name: /try playing anyway/i }));

    expect(screen.queryByText(/may not play in your browser/i)).toBeNull();
  });
});

describe("ResultsView source parity", () => {
  it("renders the same table from the API and static sources", () => {
    const job = source(TRACKS).job;
    const live = render(<ResultsView source={apiSource(job)} />);
    const liveTable = live.container.querySelector("table")!.textContent;
    live.unmount();

    const frozen = render(<ResultsView source={staticSource(job, "/samples")} />);
    expect(frozen.container.querySelector("table")!.textContent).toBe(liveTable);
    expect(frozen.container.querySelector("video")).toHaveAttribute(
      "src",
      "/samples/j1/annotated.mp4",
    );
  });

  it("uses the recorded basename for static AVI playback and download", () => {
    const job = source(TRACKS, {
      video_info: { fps: 30, width: 1280, height: 720, total_frames: 300, output: "annotated.avi" },
      warnings: ["Video may not play in browsers; download it to view."],
    }).job;
    const view = render(<ResultsView source={staticSource(job, "/samples")} />);

    expect(view.container.querySelector("video")).toHaveAttribute(
      "src",
      "/samples/j1/annotated.avi",
    );
    fireEvent.click(screen.getByRole("button", { name: /download/i }));
    const video = screen.getByRole("menuitem", { name: /annotated video/i });
    expect(video).toHaveAttribute("href", "/samples/j1/annotated.avi");
    expect(video).toHaveAttribute("download", "annotated.avi");
  });

  it("builds no static video URL when the job has no recorded output", () => {
    const job = source(TRACKS, {
      video_info: { fps: 30, width: 1280, height: 720, total_frames: 300, output: null },
      warnings: ["Video could not be encoded."],
    }).job;
    const frozen = staticSource(job, "/samples");

    expect(frozen.urls.video).toBe("");
    expect(frozen.urls.summaryCsv).toBe("/samples/j1/summary.csv");
    const view = render(<ResultsView source={frozen} />);
    expect(view.container.querySelector("video")).toBeNull();
    fireEvent.click(screen.getByRole("button", { name: /download/i }));
    const video = screen.getByRole("menuitem", { name: /annotated video/i });
    expect(video).toHaveAttribute("aria-disabled", "true");
    expect(video).not.toHaveAttribute("href");
  });
});

describe("ResultsView for a cancelled job", () => {
  it("shows status only, with no table, player or results", () => {
    const { container } = render(
      <ResultsView source={source([], { status: "cancelled", summary: null, video_info: null })} />,
    );

    expect(screen.getByText("Cancelled")).toBeInTheDocument();
    expect(screen.getByText(/partial results were discarded/i)).toBeInTheDocument();
    expect(screen.queryByRole("table")).toBeNull();
    expect(container.querySelector("video")).toBeNull();
  });
});

describe("ResultsView download menu closing", () => {
  it("closes on Escape and returns focus to the Download button", () => {
    render(<ResultsView source={source(TRACKS)} />);
    const button = screen.getByRole("button", { name: /download/i });
    fireEvent.click(button);
    expect(screen.getByRole("menu")).toBeInTheDocument();

    fireEvent.keyDown(document, { key: "Escape" });

    expect(screen.queryByRole("menu")).toBeNull();
    expect(button).toHaveAttribute("aria-expanded", "false");
    expect(button).toHaveFocus();
  });

  it("closes on a press outside the menu but not inside it", () => {
    render(<ResultsView source={source(TRACKS)} />);
    fireEvent.click(screen.getByRole("button", { name: /download/i }));

    fireEvent.mouseDown(screen.getByRole("menuitem", { name: /summary csv/i }));
    expect(screen.getByRole("menu")).toBeInTheDocument();

    fireEvent.mouseDown(screen.getByRole("row", { name: /48KTR219/ }));
    expect(screen.queryByRole("menu")).toBeNull();
  });

  it("closes after choosing a download, but a disabled item keeps it open", () => {
    const { unmount } = render(<ResultsView source={source(TRACKS)} />);
    fireEvent.click(screen.getByRole("button", { name: /download/i }));
    const csv = screen.getByRole("menuitem", { name: /summary csv/i });
    csv.addEventListener("click", (event) => event.preventDefault());

    fireEvent.click(csv);
    expect(screen.queryByRole("menu")).toBeNull();
    unmount();

    render(
      <ResultsView
        source={source(TRACKS, { video_info: { fps: 30, width: 1, height: 1, total_frames: 1, output: null } })}
      />,
    );
    fireEvent.click(screen.getByRole("button", { name: /download/i }));
    fireEvent.click(screen.getByRole("menuitem", { name: /annotated video/i }));
    expect(screen.getByRole("menu")).toBeInTheDocument();
  });

  it("closes when focus leaves the menu, but not when it moves between items", () => {
    render(<ResultsView source={source(TRACKS)} />);
    fireEvent.click(screen.getByRole("button", { name: /download/i }));
    const csv = screen.getByRole("menuitem", { name: /summary csv/i });
    const json = screen.getByRole("menuitem", { name: /detailed.*json/i });

    fireEvent.focusOut(csv, { relatedTarget: json });
    expect(screen.getByRole("menu")).toBeInTheDocument();

    fireEvent.focusOut(csv, { relatedTarget: document.body });
    expect(screen.queryByRole("menu")).toBeNull();
  });
});

describe("ResultsView without a valid video", () => {
  const noVideo: Partial<Job> = {
    video_info: { fps: 30, width: 1280, height: 720, total_frames: 300, output: null },
    warnings: ["Video could not be encoded."],
  };

  it("keeps the table and shows a warning, with no player and no seeking", () => {
    const { container } = render(<ResultsView source={source(TRACKS, noVideo)} />);

    expect(container.querySelector("video")).toBeNull();
    expect(screen.getByRole("alert")).toHaveTextContent(/annotated video could not be created/i);
    expect(screen.getByRole("row", { name: /48KTR219/ })).toBeInTheDocument();

    fireEvent.click(screen.getByRole("row", { name: /12ABC345/ }));
    expect(screen.getByRole("row", { name: /12ABC345/ })).not.toHaveAttribute("aria-current");
  });
});
