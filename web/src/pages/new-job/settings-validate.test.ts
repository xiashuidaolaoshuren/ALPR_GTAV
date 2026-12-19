import { describe, expect, it } from "vitest";

import type { SettingsCatalog } from "@/api/types";
import { validateSettings } from "@/pages/new-job/settings-validate";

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

const clean = {
  "detection.confidence_threshold": 0.25,
  "tracking.ocr_interval": 30,
  "recognition.regex": "^\\d{2}[A-Z]{3}\\d{3}$",
  "preprocessing.gaussian_kernel_size": [3, 3],
};

describe("validateSettings", () => {
  it("returns no errors for clean values", () => {
    expect(validateSettings(catalog, clean)).toEqual({});
  });

  it("reports a number outside its range", () => {
    const errors = validateSettings(catalog, { ...clean, "detection.confidence_threshold": 1.5 });
    expect(errors["detection.confidence_threshold"]).toMatch(/at most 1/);
  });

  it("reports a non-integer for an integer setting", () => {
    const errors = validateSettings(catalog, { ...clean, "tracking.ocr_interval": 2.5 });
    expect(errors["tracking.ocr_interval"]).toMatch(/whole number/);
  });

  it("reports a blank regex", () => {
    const errors = validateSettings(catalog, { ...clean, "recognition.regex": "   " });
    expect(errors["recognition.regex"]).toMatch(/blank/);
  });

  it("reports an even kernel size when odd is required", () => {
    const errors = validateSettings(catalog, { ...clean, "preprocessing.gaussian_kernel_size": [4, 3] });
    expect(errors["preprocessing.gaussian_kernel_size"]).toMatch(/odd/);
  });
});
