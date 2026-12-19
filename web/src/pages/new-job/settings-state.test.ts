import { describe, expect, it } from "vitest";

import type { SettingsCatalog } from "@/api/types";
import { buildOverrides, initialValues } from "@/pages/new-job/settings-state";

const catalog: SettingsCatalog = {
  basic: [
    { key: "detection.confidence_threshold", type: "number", default: 0.25, minimum: 0, maximum: 1 },
    { key: "tracking.ocr_interval", type: "integer", default: 30, minimum: 1, maximum: 300 },
  ],
  advanced: [
    { key: "recognition.regex", type: "string", default: "^\\d{2}[A-Z]{3}\\d{3}$" },
    { key: "preprocessing.gaussian_kernel_size", type: "integer_pair", default: [3, 3], length: 2, odd: true, minimum: 1 },
  ],
};

describe("settings state", () => {
  it("seeds every control with its descriptor default", () => {
    expect(initialValues(catalog)).toEqual({
      "detection.confidence_threshold": 0.25,
      "tracking.ocr_interval": 30,
      "recognition.regex": "^\\d{2}[A-Z]{3}\\d{3}$",
      "preprocessing.gaussian_kernel_size": [3, 3],
    });
  });

  it("sends only the values that differ from their defaults", () => {
    const values = initialValues(catalog);
    expect(buildOverrides(catalog, values)).toEqual({});

    values["tracking.ocr_interval"] = 12;
    values["preprocessing.gaussian_kernel_size"] = [5, 5];
    expect(buildOverrides(catalog, values)).toEqual({
      "tracking.ocr_interval": 12,
      "preprocessing.gaussian_kernel_size": [5, 5],
    });
  });

  it("treats an equal array as unchanged", () => {
    const values = initialValues(catalog);
    values["preprocessing.gaussian_kernel_size"] = [3, 3];
    expect(buildOverrides(catalog, values)).toEqual({});
  });
});
