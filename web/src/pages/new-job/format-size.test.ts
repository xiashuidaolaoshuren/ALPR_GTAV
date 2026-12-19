import { describe, expect, it } from "vitest";

import { formatFileSize } from "@/pages/new-job/format-size";

describe("formatFileSize", () => {
  it("shows megabytes with one decimal place", () => {
    expect(formatFileSize(296_000_000)).toBe("296.0 MB");
    expect(formatFileSize(1_500_000)).toBe("1.5 MB");
  });

  it("shows zero as 0.0 MB", () => {
    expect(formatFileSize(0)).toBe("0.0 MB");
  });
});
