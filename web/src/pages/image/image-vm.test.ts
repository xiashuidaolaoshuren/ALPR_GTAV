import { describe, expect, it } from "vitest";

import type { ImageResult } from "@/api/types";
import { toImageVm } from "@/pages/image/image-vm";

function result(plates: ImageResult["plates"], annotated = "AAAA"): ImageResult {
  return { plates, annotated_png: annotated };
}

describe("toImageVm", () => {
  it("builds a PNG data URL from the raw base64 and counts the rows", () => {
    const vm = toImageVm(result([{ text: "46AQV201", confidence: 0.95, bbox: [1, 2, 3, 4] }]));
    expect(vm.annotatedSrc).toBe("data:image/png;base64,AAAA");
    expect(vm.count).toBe(1);
  });

  it("keeps detection order and duplicate text as separate rows", () => {
    const vm = toImageVm(
      result([
        { text: "AAA111", confidence: 0.5, bbox: [0, 0, 1, 1] },
        { text: "BBB222", confidence: 0.99, bbox: [0, 0, 1, 1] },
        { text: "AAA111", confidence: 0.8, bbox: [0, 0, 1, 1] },
      ]),
    );
    expect(vm.rows.map((row) => row.plate)).toEqual(["AAA111", "BBB222", "AAA111"]);
    expect(new Set(vm.rows.map((row) => row.key)).size).toBe(3);
  });

  it("formats confidence to one decimal and tiers it: high at 90%, mid at 75%, else low", () => {
    const vm = toImageVm(
      result([
        { text: "H", confidence: 0.9, bbox: [0, 0, 1, 1] },
        { text: "M", confidence: 0.75, bbox: [0, 0, 1, 1] },
        { text: "L", confidence: 0.6, bbox: [0, 0, 1, 1] },
      ]),
    );
    expect(vm.rows.map((row) => row.confidencePct)).toEqual(["90.0", "75.0", "60.0"]);
    expect(vm.rows.map((row) => row.tier)).toEqual(["high", "mid", "low"]);
  });

  it("flags readings below 70% as low", () => {
    const vm = toImageVm(
      result([
        { text: "A", confidence: 0.7, bbox: [0, 0, 1, 1] },
        { text: "B", confidence: 0.69, bbox: [0, 0, 1, 1] },
      ]),
    );
    expect(vm.rows.map((row) => row.low)).toEqual([false, true]);
  });

  it("gives zero rows for an empty plate list", () => {
    const vm = toImageVm(result([]));
    expect(vm.rows).toEqual([]);
    expect(vm.count).toBe(0);
  });
});
