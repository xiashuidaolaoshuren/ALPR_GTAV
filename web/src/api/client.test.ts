import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { api, ApiError, request } from "@/api/client";

function jsonResponse(status: number, body: unknown): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json" },
  });
}

beforeEach(() => {
  vi.stubGlobal("fetch", vi.fn());
});

afterEach(() => {
  vi.unstubAllGlobals();
});

describe("request errors", () => {
  it("throws ApiError with the status and a string detail", async () => {
    vi.mocked(fetch).mockResolvedValue(jsonResponse(404, { detail: "Job not found" }));
    const error = await request("/api/jobs/x").catch((e: unknown) => e);
    expect(error).toBeInstanceOf(ApiError);
    expect(error).toMatchObject({ status: 404, message: "Job not found" });
  });

  it("joins validation messages when detail is a list", async () => {
    vi.mocked(fetch).mockResolvedValue(
      jsonResponse(422, {
        detail: [{ msg: "Invalid setting: a" }, { msg: "Invalid setting: b" }],
      }),
    );
    const error = await request("/api/jobs").catch((e: unknown) => e);
    expect(error).toMatchObject({
      status: 422,
      message: "Invalid setting: a; Invalid setting: b",
    });
  });
});

describe("api GET helpers", () => {
  it("fetch the documented paths and return the parsed JSON", async () => {
    vi.mocked(fetch).mockResolvedValue(jsonResponse(200, { status: "ok" }));
    await expect(api.health()).resolves.toEqual({ status: "ok" });
    expect(fetch).toHaveBeenLastCalledWith("/api/health", undefined);

    vi.mocked(fetch).mockResolvedValue(jsonResponse(200, { id: "job-1" }));
    await expect(api.getJob("job-1")).resolves.toEqual({ id: "job-1" });
    expect(fetch).toHaveBeenLastCalledWith("/api/jobs/job-1", undefined);

    vi.mocked(fetch).mockResolvedValue(jsonResponse(200, []));
    await expect(api.listJobs()).resolves.toEqual([]);
    expect(fetch).toHaveBeenLastCalledWith("/api/jobs", undefined);

    vi.mocked(fetch).mockResolvedValue(jsonResponse(200, { basic: [], advanced: [] }));
    await expect(api.settings()).resolves.toEqual({ basic: [], advanced: [] });
    expect(fetch).toHaveBeenLastCalledWith("/api/settings", undefined);
  });
});

describe("api.submitJob", () => {
  it("posts the file and non-empty settings as multipart form data", async () => {
    vi.mocked(fetch).mockResolvedValue(jsonResponse(202, { id: "job-9" }));
    const file = new File(["x"], "clip.mp4", { type: "video/mp4" });

    await expect(
      api.submitJob(file, { "detection.confidence_threshold": 0.5 }),
    ).resolves.toEqual({ id: "job-9" });

    const [path, init] = vi.mocked(fetch).mock.calls.at(-1)!;
    expect(path).toBe("/api/jobs");
    expect(init?.method).toBe("POST");
    const body = init?.body as FormData;
    expect((body.get("file") as File).name).toBe("clip.mp4");
    expect(JSON.parse(body.get("settings") as string)).toEqual({
      "detection.confidence_threshold": 0.5,
    });
  });

  it("omits the settings field when there are no overrides", async () => {
    vi.mocked(fetch).mockResolvedValue(jsonResponse(202, { id: "job-10" }));
    await api.submitJob(new File(["x"], "clip.mp4"), {});
    const body = vi.mocked(fetch).mock.calls.at(-1)![1]!.body as FormData;
    expect(body.has("settings")).toBe(false);
  });
});

describe("api job actions and URLs", () => {
  it("cancelJob posts to the cancel route and returns the job", async () => {
    vi.mocked(fetch).mockResolvedValue(jsonResponse(200, { id: "j", status: "cancelled" }));
    await expect(api.cancelJob("j")).resolves.toMatchObject({ status: "cancelled" });
    expect(vi.mocked(fetch).mock.calls.at(-1)).toEqual([
      "/api/jobs/j/cancel",
      { method: "POST" },
    ]);
  });

  it("deleteJob sends DELETE and resolves on 204 with no body", async () => {
    vi.mocked(fetch).mockResolvedValue(new Response(null, { status: 204 }));
    await expect(api.deleteJob("j")).resolves.toBeUndefined();
    expect(vi.mocked(fetch).mock.calls.at(-1)).toEqual([
      "/api/jobs/j",
      { method: "DELETE" },
    ]);
  });

  it("builds the download and video URLs for a job", () => {
    expect(api.urls.video("j")).toBe("/api/jobs/j/video");
    expect(api.urls.summaryCsv("j")).toBe("/api/jobs/j/summary.csv");
    expect(api.urls.platesJson("j")).toBe("/api/jobs/j/plates.json");
    expect(api.urls.platesCsv("j")).toBe("/api/jobs/j/plates.csv");
  });
});
