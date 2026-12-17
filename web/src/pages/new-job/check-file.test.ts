import { describe, expect, it } from "vitest";

import { MAX_UPLOAD_BYTES, checkVideoFile } from "@/pages/new-job/check-file";

describe("checkVideoFile", () => {
  it("accepts supported video extensions in any case up to the server limit", () => {
    expect(checkVideoFile({ name: "clip.MP4", size: 1024 })).toEqual({ ok: true });
    expect(checkVideoFile({ name: "clip.avi", size: 1024 })).toEqual({ ok: true });
    expect(checkVideoFile({ name: "clip.mov", size: 1024 })).toEqual({ ok: true });
    expect(checkVideoFile({ name: "clip.mkv", size: MAX_UPLOAD_BYTES })).toEqual({ ok: true });
  });

  it("rejects other extensions as a type error", () => {
    expect(checkVideoFile({ name: "capture.webm", size: 1024 })).toEqual({
      ok: false,
      kind: "type",
    });
  });

  it("rejects files over the server limit as a size error", () => {
    expect(checkVideoFile({ name: "clip.mp4", size: MAX_UPLOAD_BYTES + 1 })).toEqual({
      ok: false,
      kind: "size",
    });
  });

  it("uses the server's 500 000 000 byte limit", () => {
    expect(MAX_UPLOAD_BYTES).toBe(500_000_000);
  });
});
