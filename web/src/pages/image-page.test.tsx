import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { act, fireEvent, render, screen, within } from "@testing-library/react";
import { MemoryRouter } from "react-router";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { ImagePage } from "@/pages/image-page";
import { jsonResponse, stubFetch } from "@/test/fetch";

beforeEach(() => {
  vi.stubGlobal("URL", Object.assign(URL, {
    createObjectURL: vi.fn(() => "blob:preview"),
    revokeObjectURL: vi.fn(),
  }));
});

afterEach(() => {
  vi.unstubAllGlobals();
});

function renderImagePage() {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  return render(
    <QueryClientProvider client={client}>
      <MemoryRouter initialEntries={["/image"]}>
        <ImagePage />
      </MemoryRouter>
    </QueryClientProvider>,
  );
}

describe("ImagePage results", () => {
  it("shows the annotated image, a count, one row per plate, and Run again", async () => {
    stubFetch({
      "POST /api/images": () =>
        jsonResponse(200, {
          plates: [
            { text: "46AQV201", confidence: 0.9994, bbox: [844, 551, 931, 600] },
            { text: "46AQV201", confidence: 0.8, bbox: [10, 10, 40, 30] },
          ],
          annotated_png: "AAAA",
        }),
    });
    renderImagePage();
    const png = new File(["x"], "plate.png", { type: "image/png" });
    fireEvent.change(screen.getByLabelText("Choose image file"), { target: { files: [png] } });
    fireEvent.click(screen.getByRole("button", { name: /recognize plates/i }));

    const annotated = await screen.findByAltText("Annotated screenshot");
    expect(annotated).toHaveAttribute("src", "data:image/png;base64,AAAA");
    expect(screen.getByText("Annotated")).toBeInTheDocument();

    const table = screen.getByRole("table", { name: "Recognized plates in this image" });
    const rows = within(table).getAllByRole("row").slice(1);
    expect(rows).toHaveLength(2);
    expect(within(rows[0]).getByText("46AQV201")).toBeInTheDocument();
    expect(within(rows[0]).getByText("99.9%")).toBeInTheDocument();
    expect(within(rows[1]).getByText("80.0%")).toBeInTheDocument();
    expect(screen.getByText("2")).toBeInTheDocument();

    expect(screen.getByRole("button", { name: /run again/i })).toBeEnabled();
  });
});

describe("ImagePage busy response", () => {
  it("keeps the selected image, offers Retry, and replaces the busy state on success", async () => {
    let attempt = 0;
    const calls = stubFetch({
      "POST /api/images": () => {
        attempt += 1;
        return attempt === 1
          ? jsonResponse(409, {
              code: "inference_busy",
              detail: "Models are busy. Try again shortly.",
            })
          : jsonResponse(200, {
              plates: [{ text: "46AQV201", confidence: 0.99, bbox: [1, 2, 3, 4] }],
              annotated_png: "AAAA",
            });
      },
    });
    renderImagePage();
    const png = new File(["x"], "plate.png", { type: "image/png" });
    fireEvent.change(screen.getByLabelText("Choose image file"), { target: { files: [png] } });
    fireEvent.click(screen.getByRole("button", { name: /recognize plates/i }));

    const alert = await screen.findByRole("alert");
    expect(alert).toHaveTextContent("Models are busy");
    expect(alert).toHaveTextContent("Your image is still selected. Try again shortly.");
    expect(alert).not.toHaveTextContent(/video/i);
    expect(screen.getByText("plate.png")).toBeInTheDocument();
    const results = screen.getByRole("region", { name: "Recognized plates" });
    expect(results).toHaveTextContent("Not analyzed: models busy");
    expect(results).toHaveTextContent(/retry/i);
    expect(results).not.toHaveTextContent(/video/i);

    fireEvent.click(screen.getByRole("button", { name: /retry/i }));

    expect(await screen.findByText("46AQV201")).toBeInTheDocument();
    expect(screen.queryByText("Models are busy")).toBeNull();
    const posts = calls.filter((call) => call.path === "/api/images");
    expect(posts).toHaveLength(2);
    expect(posts[1].init?.body).toBeInstanceOf(FormData);
  });
});

describe("ImagePage changing the image mid-request", () => {
  it("discards a late result and revokes the preview when the image is removed", async () => {
    let release!: (response: Response) => void;
    stubFetch({
      "POST /api/images": () =>
        new Promise<Response>((resolve) => {
          release = resolve;
        }),
    });
    renderImagePage();
    const png = new File(["x"], "plate.png", { type: "image/png" });
    fireEvent.change(screen.getByLabelText("Choose image file"), { target: { files: [png] } });
    fireEvent.click(screen.getByRole("button", { name: /recognize plates/i }));
    await screen.findByText("Recognizing plates…");

    fireEvent.click(screen.getByRole("button", { name: "Remove image" }));

    expect(screen.getByText("Drag a screenshot here")).toBeInTheDocument();
    expect(URL.revokeObjectURL).toHaveBeenCalledWith("blob:preview");
    await act(async () => {
      release(
        jsonResponse(200, {
          plates: [{ text: "46AQV201", confidence: 0.99, bbox: [1, 2, 3, 4] }],
          annotated_png: "AAAA",
        }),
      );
    });
    expect(screen.queryByText("46AQV201")).toBeNull();
    expect(screen.queryByAltText("Annotated screenshot")).toBeNull();
  });

  it("discards a late result when another image is chosen", async () => {
    let release!: (response: Response) => void;
    stubFetch({
      "POST /api/images": () =>
        new Promise<Response>((resolve) => {
          release = resolve;
        }),
    });
    renderImagePage();
    const first = new File(["x"], "first.png", { type: "image/png" });
    fireEvent.change(screen.getByLabelText("Choose image file"), { target: { files: [first] } });
    fireEvent.click(screen.getByRole("button", { name: /recognize plates/i }));
    await screen.findByText("Recognizing plates…");

    const second = new File(["y"], "second.png", { type: "image/png" });
    fireEvent.change(screen.getByLabelText("Choose image file"), { target: { files: [second] } });
    expect(screen.getByText("second.png")).toBeInTheDocument();
    await act(async () => {
      release(
        jsonResponse(200, {
          plates: [{ text: "46AQV201", confidence: 0.99, bbox: [1, 2, 3, 4] }],
          annotated_png: "AAAA",
        }),
      );
    });
    expect(screen.queryByText("46AQV201")).toBeNull();
    expect(screen.getByRole("button", { name: /recognize plates/i })).toBeEnabled();
  });
});

describe("ImagePage request errors", () => {
  it("shows the server's message for a rejected image and keeps the selected file", async () => {
    stubFetch({
      "POST /api/images": () =>
        jsonResponse(413, { detail: "Image exceeds 16 MP limit" }),
    });
    renderImagePage();
    const png = new File(["x"], "huge.png", { type: "image/png" });
    fireEvent.change(screen.getByLabelText("Choose image file"), { target: { files: [png] } });
    fireEvent.click(screen.getByRole("button", { name: /recognize plates/i }));

    expect(await screen.findByText("Image exceeds 16 MP limit")).toBeInTheDocument();
    expect(screen.getByRole("alert")).toHaveTextContent("Image exceeds 16 MP limit");
    expect(screen.getByText("huge.png")).toBeInTheDocument();
    expect(screen.queryByText("Models are busy")).toBeNull();
  });
});

describe("ImagePage busy actions", () => {
  it("offers Retry as the only recognize action while busy", async () => {
    stubFetch({
      "POST /api/images": () =>
        jsonResponse(409, {
          code: "inference_busy",
          detail: "Models are busy. Try again shortly.",
        }),
    });
    renderImagePage();
    const png = new File(["x"], "plate.png", { type: "image/png" });
    fireEvent.change(screen.getByLabelText("Choose image file"), { target: { files: [png] } });
    fireEvent.click(screen.getByRole("button", { name: /recognize plates/i }));

    expect(await screen.findByRole("button", { name: /retry/i })).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: /recognize plates/i })).toBeNull();
  });
});

describe("ImagePage empty result", () => {
  it("keeps the annotated image and says no plates were recognized", async () => {
    stubFetch({
      "POST /api/images": () => jsonResponse(200, { plates: [], annotated_png: "AAAA" }),
    });
    renderImagePage();
    const png = new File(["x"], "empty.png", { type: "image/png" });
    fireEvent.change(screen.getByLabelText("Choose image file"), { target: { files: [png] } });
    fireEvent.click(screen.getByRole("button", { name: /recognize plates/i }));

    expect(await screen.findByAltText("Annotated screenshot")).toBeInTheDocument();
    expect(screen.getByText("No plates recognized")).toBeInTheDocument();
    expect(screen.queryByRole("table")).toBeNull();
  });
});

describe("ImagePage recognition pending state", () => {
  it("disables the button, shows the overlay, marks plates busy, sends one request", async () => {
    let release!: (response: Response) => void;
    const calls = stubFetch({
      "POST /api/images": () =>
        new Promise<Response>((resolve) => {
          release = resolve;
        }),
    });
    renderImagePage();
    const png = new File(["x"], "plate.png", { type: "image/png" });
    fireEvent.change(screen.getByLabelText("Choose image file"), { target: { files: [png] } });

    fireEvent.click(screen.getByRole("button", { name: /recognize plates/i }));

    expect(await screen.findByText("Recognizing plates…")).toBeInTheDocument();
    const pending = screen.getByRole("button", { name: /recognizing/i });
    expect(pending).toBeDisabled();
    fireEvent.click(pending);
    expect(screen.getByRole("region", { name: "Recognized plates" })).toHaveAttribute(
      "aria-busy",
      "true",
    );
    expect(calls.filter((call) => call.path === "/api/images")).toHaveLength(1);

    await act(async () => {
      release(jsonResponse(200, { plates: [], annotated_png: "AAAA" }));
    });
  });
});

describe("ImagePage idle plates card", () => {
  it("says there are no results yet, first asking for a screenshot, then for Recognize", () => {
    renderImagePage();
    const card = screen.getByRole("region", { name: "Recognized plates" });
    expect(card).toHaveTextContent("No results yet");
    expect(card).toHaveTextContent("Choose a screenshot to see recognized plates here.");

    const png = new File(["x"], "plate.png", { type: "image/png" });
    fireEvent.change(screen.getByLabelText("Choose image file"), { target: { files: [png] } });

    expect(card).toHaveTextContent("No results yet");
    expect(card).toHaveTextContent("Select Recognize plates to read the plates in this image.");
  });
});

describe("ImagePage preview URLs", () => {
  it("never shows a preview URL after it has been revoked when the image is replaced", () => {
    let next = 0;
    const shownWhenRevoked: string[] = [];
    vi.mocked(URL.createObjectURL).mockImplementation(() => `blob:${++next}`);
    vi.mocked(URL.revokeObjectURL).mockImplementation((url: string) => {
      const img = document.querySelector<HTMLImageElement>(".im-frame img");
      if (img?.getAttribute("src") === url) shownWhenRevoked.push(url);
    });
    stubFetch({});
    renderImagePage();
    const input = screen.getByLabelText("Choose image file");

    const first = new File(["x"], "a.png", { type: "image/png" });
    const second = new File(["y"], "b.png", { type: "image/png" });
    fireEvent.change(input, { target: { files: [first] } });
    fireEvent.change(input, { target: { files: [second] } });

    expect(shownWhenRevoked).toEqual([]);
    expect(screen.getByAltText("Selected screenshot")).toHaveAttribute("src", `blob:${next}`);
  });
});

describe("ImagePage file choice", () => {
  it("shows the file card and an enabled Recognize button for a valid PNG, not uploading", () => {
    const calls = stubFetch({});
    renderImagePage();

    const png = new File(["x"], "plate.png", { type: "image/png" });
    fireEvent.change(screen.getByLabelText("Choose image file"), { target: { files: [png] } });

    expect(screen.getByText("plate.png")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /recognize plates/i })).toBeEnabled();
    expect(calls).toEqual([]);
  });

  it("accepts a dropped PNG through the same check as a chosen file", () => {
    renderImagePage();

    const png = new File(["x"], "dropped.png", { type: "image/png" });
    fireEvent.drop(screen.getByRole("group", { name: "Source image" }), {
      dataTransfer: { files: [png] },
    });

    expect(screen.getByText("dropped.png")).toBeInTheDocument();
  });

  it("names the rejected file in the unsupported-type alert", () => {
    renderImagePage();
    const bmp = new File(["x"], "shot.bmp", { type: "image/bmp" });
    fireEvent.change(screen.getByLabelText("Choose image file"), { target: { files: [bmp] } });

    expect(screen.getByRole("alert")).toHaveTextContent(
      "shot.bmp isn't an image. Choose a PNG, JPEG or WebP file.",
    );
  });

  it("titles an oversized image as too large, not as an unsupported type", () => {
    const calls = stubFetch({});
    renderImagePage();
    const big = new File(["x"], "big.png", { type: "image/png" });
    Object.defineProperty(big, "size", { value: 20_000_001 });
    fireEvent.change(screen.getByLabelText("Choose image file"), { target: { files: [big] } });

    const alert = screen.getByRole("alert");
    expect(alert).toHaveTextContent("Image too large");
    expect(alert).toHaveTextContent("big.png is over the 20 MB limit.");
    expect(alert).not.toHaveTextContent("Unsupported file type");
    expect(calls).toEqual([]);
  });

  it("shows the unsupported-type alert for a BMP and sends no request", () => {
    const calls = stubFetch({});
    renderImagePage();

    const bmp = new File(["x"], "shot.bmp", { type: "image/bmp" });
    fireEvent.change(screen.getByLabelText("Choose image file"), { target: { files: [bmp] } });

    expect(screen.getByRole("alert")).toHaveTextContent("Unsupported file type");
    expect(screen.queryByRole("button", { name: /recognize plates/i })).toBeNull();
    expect(calls).toEqual([]);
  });
});
