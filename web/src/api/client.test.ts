import { describe, expect, it } from "vitest";

import { api, ApiError, request } from "@/api/client";
import { jsonResponse, stubFetch } from "@/test/fetch";

describe("request errors", () => {
  it("throws ApiError with the status and a string detail", async () => {
    stubFetch({
      "GET /api/jobs/x": () => jsonResponse(404, { detail: "Job not found" }),
    });
    const error = await request("/api/jobs/x").catch((e: unknown) => e);
    expect(error).toBeInstanceOf(ApiError);
    expect(error).toMatchObject({ status: 404, message: "Job not found" });
  });

  it("exposes the top-level error code on ApiError", async () => {
    stubFetch({
      "POST /api/images": () =>
        jsonResponse(409, { code: "inference_busy", detail: "Models are busy. Try again shortly." }),
    });
    const error = await request("/api/images", { method: "POST" }).catch((e: unknown) => e);
    expect(error).toMatchObject({
      status: 409,
      message: "Models are busy. Try again shortly.",
      code: "inference_busy",
    });
  });

  it("joins validation messages when detail is a list", async () => {
    stubFetch({
      "GET /api/jobs": () =>
        jsonResponse(422, {
          detail: [{ msg: "Invalid setting: a" }, { msg: "Invalid setting: b" }],
        }),
    });
    const error = await request("/api/jobs").catch((e: unknown) => e);
    expect(error).toMatchObject({
      status: 422,
      message: "Invalid setting: a; Invalid setting: b",
    });
  });
});

describe("api GET helpers", () => {
  it("fetch the documented paths and return the parsed JSON", async () => {
    const calls = stubFetch({
      "GET /api/health": () => jsonResponse(200, { status: "ok" }),
      "GET /api/jobs/job-1": () => jsonResponse(200, { id: "job-1" }),
      "GET /api/jobs": () => jsonResponse(200, []),
      "GET /api/settings": () => jsonResponse(200, { basic: [], advanced: [] }),
    });
    await expect(api.health()).resolves.toEqual({ status: "ok" });
    await expect(api.getJob("job-1")).resolves.toEqual({ id: "job-1" });
    await expect(api.listJobs()).resolves.toEqual([]);
    await expect(api.settings()).resolves.toEqual({ basic: [], advanced: [] });

    expect(calls.map(({ path, method }) => ({ path, method }))).toEqual([
      { path: "/api/health", method: "GET" },
      { path: "/api/jobs/job-1", method: "GET" },
      { path: "/api/jobs", method: "GET" },
      { path: "/api/settings", method: "GET" },
    ]);
  });
});

describe("api.submitJob", () => {
  it("posts the file and non-empty settings as multipart form data", async () => {
    const calls = stubFetch({
      "POST /api/jobs": () => jsonResponse(202, { id: "job-9" }),
    });
    const file = new File(["x"], "clip.mp4", { type: "video/mp4" });

    await expect(
      api.submitJob(file, { "detection.confidence_threshold": 0.5 }),
    ).resolves.toEqual({ id: "job-9" });

    const [call] = calls;
    expect(call.path).toBe("/api/jobs");
    expect(call.method).toBe("POST");
    const body = call.init?.body as FormData;
    expect((body.get("file") as File).name).toBe("clip.mp4");
    expect(JSON.parse(body.get("settings") as string)).toEqual({
      "detection.confidence_threshold": 0.5,
    });
  });

  it("omits the settings field when there are no overrides", async () => {
    const calls = stubFetch({
      "POST /api/jobs": () => jsonResponse(202, { id: "job-10" }),
    });
    await api.submitJob(new File(["x"], "clip.mp4"), {});
    const body = calls[0].init?.body as FormData;
    expect(body.has("settings")).toBe(false);
  });
});

describe("api.detectImage", () => {
  it("posts the image as multipart file data and returns plates and the annotated PNG", async () => {
    const calls = stubFetch({
      "POST /api/images": () =>
        jsonResponse(200, {
          plates: [{ text: "46AQV201", confidence: 0.99, bbox: [1, 2, 3, 4] }],
          annotated_png: "AAAA",
        }),
    });
    const file = new File(["x"], "shot.png", { type: "image/png" });

    await expect(api.detectImage(file)).resolves.toEqual({
      plates: [{ text: "46AQV201", confidence: 0.99, bbox: [1, 2, 3, 4] }],
      annotated_png: "AAAA",
    });

    const [call] = calls;
    expect(call.path).toBe("/api/images");
    expect(call.method).toBe("POST");
    const body = call.init?.body as FormData;
    expect((body.get("file") as File).name).toBe("shot.png");
  });
});

describe("api job actions and URLs", () => {
  it("cancelJob posts to the cancel route and returns the job", async () => {
    const calls = stubFetch({
      "POST /api/jobs/j/cancel": () => jsonResponse(200, { id: "j", status: "cancelled" }),
    });
    await expect(api.cancelJob("j")).resolves.toMatchObject({ status: "cancelled" });
    expect(calls).toEqual([
      { path: "/api/jobs/j/cancel", method: "POST", init: { method: "POST" } },
    ]);
  });

  it("deleteJob sends DELETE and resolves on 204 with no body", async () => {
    const calls = stubFetch({
      "DELETE /api/jobs/j": () => new Response(null, { status: 204 }),
    });
    await expect(api.deleteJob("j")).resolves.toBeUndefined();
    expect(calls).toEqual([
      { path: "/api/jobs/j", method: "DELETE", init: { method: "DELETE" } },
    ]);
  });

  it("builds the download and video URLs for a job", () => {
    expect(api.urls.video("j")).toBe("/api/jobs/j/video");
    expect(api.urls.summaryCsv("j")).toBe("/api/jobs/j/summary.csv");
    expect(api.urls.platesJson("j")).toBe("/api/jobs/j/plates.json");
    expect(api.urls.platesCsv("j")).toBe("/api/jobs/j/plates.csv");
  });
});
