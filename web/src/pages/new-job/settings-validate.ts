import type { SettingDescriptor, SettingsCatalog } from "@/api/types";

export type SettingErrors = Record<string, string>;

function checkNumber(item: SettingDescriptor, value: unknown): string | undefined {
  if (typeof value !== "number" || !Number.isFinite(value)) {
    return "Enter a number.";
  }
  if (item.type === "integer" && !Number.isInteger(value)) {
    return "Enter a whole number.";
  }
  if (item.minimum != null && value < item.minimum) {
    return `Must be at least ${item.minimum}.`;
  }
  if (item.maximum != null && value > item.maximum) {
    return `Must be at most ${item.maximum}.`;
  }
  return undefined;
}

function checkPair(item: SettingDescriptor, value: unknown): string | undefined {
  if (!Array.isArray(value) || value.length !== 2 || !value.every(Number.isInteger)) {
    return "Enter two whole numbers.";
  }
  if (item.minimum != null && value.some((part) => part < item.minimum!)) {
    return `Both values must be at least ${item.minimum}.`;
  }
  if (item.odd && value.some((part) => part % 2 === 0)) {
    return "Both values must be odd.";
  }
  return undefined;
}

function checkItem(item: SettingDescriptor, value: unknown): string | undefined {
  switch (item.type) {
    case "number":
    case "integer":
      return checkNumber(item, value);
    case "integer_pair":
      return checkPair(item, value);
    case "string":
      if (typeof value !== "string" || value.trim() === "") {
        return "Enter a pattern. It can't be blank.";
      }
      return undefined;
    case "boolean":
      return typeof value === "boolean" ? undefined : "Choose on or off.";
    default:
      return undefined;
  }
}

/** Local checks that mirror the server's rules. Only blank and range/shape are checked here; regex syntax stays with the server. */
export function validateSettings(catalog: SettingsCatalog, values: Record<string, unknown>): SettingErrors {
  const errors: SettingErrors = {};
  for (const item of [...catalog.basic, ...catalog.advanced]) {
    const message = checkItem(item, values[item.key]);
    if (message !== undefined) {
      errors[item.key] = message;
    }
  }
  return errors;
}
