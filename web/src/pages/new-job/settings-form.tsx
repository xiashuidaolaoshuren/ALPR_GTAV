import { useState } from "react";

import type { SettingDescriptor, SettingsCatalog } from "@/api/types";
import { SETTING_LABELS } from "@/pages/new-job/setting-labels";
import type { SettingErrors } from "@/pages/new-job/settings-validate";

interface SettingsFormProps {
  catalog: SettingsCatalog;
  values: Record<string, unknown>;
  errors: SettingErrors;
  onChange: (key: string, value: unknown) => void;
}

function SettingField({
  item,
  value,
  error,
  onChange,
}: {
  item: SettingDescriptor;
  value: unknown;
  error?: string;
  onChange: (value: unknown) => void;
}) {
  const id = `setting-${item.key}`;
  const meta = SETTING_LABELS[item.key];
  const label = meta?.label ?? item.key;
  const help = meta?.help;
  const errorId = `${id}-error`;

  let control;
  if (item.type === "boolean") {
    control = (
      <input
        id={id}
        type="checkbox"
        className="self-start"
        checked={Boolean(value)}
        onChange={(event) => onChange(event.target.checked)}
        aria-describedby={error ? errorId : undefined}
      />
    );
  } else if (item.type === "string") {
    control = (
      <input
        id={id}
        type="text"
        value={String(value ?? "")}
        onChange={(event) => onChange(event.target.value)}
        className="w-full rounded-md border border-input bg-background px-3 py-2 font-mono text-sm"
        aria-describedby={error ? errorId : undefined}
      />
    );
  } else if (item.type === "integer_pair") {
    const pair = Array.isArray(value) ? (value as number[]) : [0, 0];
    control = (
      <div className="flex gap-2">
        {[0, 1].map((index) => (
          <input
            key={index}
            id={index === 0 ? id : `${id}-${index}`}
            type="number"
            aria-label={index === 0 ? undefined : `${label}, second value`}
            value={pair[index] ?? 0}
            onChange={(event) => {
              const next = [...pair];
              next[index] = Number(event.target.value);
              onChange(next);
            }}
            className="w-24 rounded-md border border-input bg-background px-3 py-2 font-mono text-sm"
            aria-describedby={error ? errorId : undefined}
          />
        ))}
      </div>
    );
  } else {
    const isRange = item.minimum != null && item.maximum != null && item.type === "number";
    control = isRange ? (
      <div className="flex items-center gap-3">
        <input
          id={id}
          type="range"
          min={item.minimum ?? undefined}
          max={item.maximum ?? undefined}
          step="0.01"
          value={Number(value)}
          onChange={(event) => onChange(Number(event.target.value))}
          aria-describedby={error ? errorId : undefined}
        />
        <output className="w-14 font-mono text-sm">{Number(value).toFixed(2)}</output>
      </div>
    ) : (
      <input
        id={id}
        type="number"
        min={item.minimum ?? undefined}
        max={item.maximum ?? undefined}
        step={item.type === "integer" ? 1 : "any"}
        value={Number(value)}
        onChange={(event) => onChange(Number(event.target.value))}
        className="w-32 rounded-md border border-input bg-background px-3 py-2 font-mono text-sm"
        aria-describedby={error ? errorId : undefined}
      />
    );
  }

  return (
    <div className="flex flex-col gap-1">
      <label htmlFor={id} className="text-sm font-medium">
        {label}
      </label>
      {control}
      {help && <p className="text-xs text-muted-foreground">{help}</p>}
      {error && (
        <p id={errorId} className="text-xs text-destructive" role="alert">
          {error}
        </p>
      )}
    </div>
  );
}

/** Renders exactly the descriptors the server declares; keys are never hard-coded here. */
export function SettingsForm({ catalog, values, errors, onChange }: SettingsFormProps) {
  const [advancedOpen, setAdvancedOpen] = useState(false);

  return (
    <div className="flex flex-col gap-6">
      <div className="grid grid-cols-1 gap-6 md:grid-cols-2">
        {catalog.basic.map((item) => (
          <SettingField
            key={item.key}
            item={item}
            value={values[item.key]}
            error={errors[item.key]}
            onChange={(value) => onChange(item.key, value)}
          />
        ))}
      </div>
      <div>
        <button
          type="button"
          aria-expanded={advancedOpen}
          onClick={() => setAdvancedOpen((open) => !open)}
          className="text-sm font-medium underline-offset-4 hover:underline"
        >
          Advanced
        </button>
        {advancedOpen && (
          <div className="mt-4 grid grid-cols-1 gap-6 md:grid-cols-2">
            {catalog.advanced.map((item) => (
              <SettingField
                key={item.key}
                item={item}
                value={values[item.key]}
                error={errors[item.key]}
                onChange={(value) => onChange(item.key, value)}
              />
            ))}
          </div>
        )}
      </div>
    </div>
  );
}
