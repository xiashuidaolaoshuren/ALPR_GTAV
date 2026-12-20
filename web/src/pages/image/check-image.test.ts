import { describe, expect, it } from "vitest";

import { checkImageFile, MAX_IMAGE_BYTES } from "@/pages/image/check-image";

describe("checkImageFile", () => {
  it("accepts PNG, JPEG and WebP files in any letter case", () => {
    expect(checkImageFile({ name: "a.png", size: 10 })).toEqual({ ok: true });
    expect(checkImageFile({ name: "b.JPG", size: 10 })).toEqual({ ok: true });
    expect(checkImageFile({ name: "c.jpeg", size: 10 })).toEqual({ ok: true });
    expect(checkImageFile({ name: "d.WebP", size: 10 })).toEqual({ ok: true });
  });

  it("rejects other formats as type errors", () => {
    expect(checkImageFile({ name: "e.bmp", size: 10 })).toEqual({ ok: false, kind: "type" });
    expect(checkImageFile({ name: "noext", size: 10 })).toEqual({ ok: false, kind: "type" });
  });

  it("accepts exactly the byte limit and rejects one byte more as a size error", () => {
    expect(MAX_IMAGE_BYTES).toBe(20_000_000);
    expect(checkImageFile({ name: "a.png", size: MAX_IMAGE_BYTES })).toEqual({ ok: true });
    expect(checkImageFile({ name: "a.png", size: MAX_IMAGE_BYTES + 1 })).toEqual({
      ok: false,
      kind: "size",
    });
  });
});
