import type { SettingDescriptor, SettingsCatalog } from "@/api/types";

export type SettingValues = Record<string, unknown>;

/** Seed every control with the default the server declares. */
export function initialValues(catalog: SettingsCatalog): SettingValues {
  const values: SettingValues = {};
  for (const item of [...catalog.basic, ...catalog.advanced]) {
    values[item.key] = item.default;
  }
  return values;
}

function sameValue(a: unknown, b: unknown): boolean {
  return JSON.stringify(a) === JSON.stringify(b);
}

/** Send only what the user changed, so an untouched form sends no settings. */
export function buildOverrides(catalog: SettingsCatalog, values: SettingValues): SettingValues {
  const overrides: SettingValues = {};
  const descriptors: SettingDescriptor[] = [...catalog.basic, ...catalog.advanced];
  for (const item of descriptors) {
    const value = values[item.key];
    if (!sameValue(value, item.default)) {
      overrides[item.key] = value;
    }
  }
  return overrides;
}
