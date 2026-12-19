import { FileVideo } from "lucide-react";
import { useMemo, useRef, useState } from "react";
import { useNavigate } from "react-router";

import { useHealth, useSettings, useSubmitJob } from "@/api/hooks";
import { checkVideoFile, MAX_UPLOAD_BYTES } from "@/pages/new-job/check-file";
import { formatFileSize } from "@/pages/new-job/format-size";
import { SettingsForm } from "@/pages/new-job/settings-form";
import { buildOverrides, initialValues } from "@/pages/new-job/settings-state";
import { validateSettings } from "@/pages/new-job/settings-validate";
import { cn } from "@/lib/utils";

const UPLOAD_ERRORS = {
  type: "Unsupported file type. Choose an MP4, AVI, MOV or MKV video.",
  size: `File is too large. The limit is ${MAX_UPLOAD_BYTES / 1_000_000} MB.`,
} as const;

type StartBlock = "submitting" | "missing-file" | "settings-loading" | "settings-error" | "invalid";

const START_HELPER: Record<StartBlock | "ready", string> = {
  submitting: "Starting your job…",
  "missing-file": "Choose a video to start.",
  "settings-loading": "Loading settings before you can start.",
  "settings-error": "Settings couldn't be loaded, so Start is unavailable.",
  invalid: "Fix the setting marked in red to start.",
  ready: "Your video stays on this machine.",
};

/** New job page: choose or drop a video, review settings, then start the job. */
export function NewJobPage() {
  const settings = useSettings();
  const health = useHealth();
  const catalog = settings.data;
  const [values, setValues] = useState<Record<string, unknown> | null>(null);
  const [file, setFile] = useState<File | null>(null);
  const [uploadError, setUploadError] = useState<string | null>(null);
  const [dragging, setDragging] = useState(false);
  const inputRef = useRef<HTMLInputElement>(null);
  const navigate = useNavigate();
  const submit = useSubmitJob();

  const current = useMemo(
    () => (catalog ? (values ?? initialValues(catalog)) : {}),
    [catalog, values],
  );
  const errors = useMemo(
    () => (catalog ? validateSettings(catalog, current) : {}),
    [catalog, current],
  );

  function chooseFile(candidate: File | undefined) {
    if (!candidate) return;
    const result = checkVideoFile(candidate);
    if (result.ok) {
      setFile(candidate);
      setUploadError(null);
    } else {
      setFile(null);
      setUploadError(UPLOAD_ERRORS[result.kind]);
    }
  }

  const hasErrors = Object.keys(errors).length > 0;
  const blocker: StartBlock | null = submit.isPending
    ? "submitting"
    : !file
      ? "missing-file"
      : settings.isPending
        ? "settings-loading"
        : settings.isError
          ? "settings-error"
          : hasErrors
            ? "invalid"
            : null;
  const helperText = START_HELPER[blocker ?? "ready"];

  return (
    <section className="flex flex-col gap-6">
      <h1 className="text-2xl font-semibold tracking-tight">New job</h1>

      <div className="grid items-start gap-5 lg:grid-cols-[minmax(0,1fr)_320px]">
        <div className="flex min-w-0 flex-col gap-6">
          <div
            role="group"
            aria-label="Source video"
            data-over={dragging || undefined}
            onDragOver={(event) => {
              event.preventDefault();
              setDragging(true);
            }}
            onDragLeave={() => setDragging(false)}
            onDrop={(event) => {
              event.preventDefault();
              setDragging(false);
              chooseFile(event.dataTransfer.files[0]);
            }}
            className="flex flex-col gap-2"
          >
            <input
              ref={inputRef}
              type="file"
              accept=".mp4,.avi,.mov,.mkv,video/*"
              aria-label="Choose video file"
              className="sr-only"
              onChange={(event) => chooseFile(event.target.files?.[0])}
            />
            {!file && (
              <div
                className={cn(
                  "grid justify-items-center gap-2 rounded-lg border-[1.5px] border-dashed border-input bg-muted px-6 py-8 text-center transition-colors duration-150",
                  dragging && "border-foreground bg-accent",
                )}
              >
                <span className="grid size-11 place-items-center rounded-full border border-border bg-background shadow-xs">
                  <FileVideo aria-hidden="true" className="size-5" />
                </span>
                <p className="font-semibold">Drag a video here</p>
                <p className="text-sm text-muted-foreground">MP4, AVI, MOV or MKV · max 500 MB</p>
                <button
                  type="button"
                  className="mt-1 rounded-md border bg-background px-3 py-1.5 text-sm shadow-xs"
                  onClick={() => inputRef.current?.click()}
                >
                  Browse files
                </button>
              </div>
            )}
            {file && (
              <div
                data-file-card
                className="flex items-center gap-3 rounded-lg border border-border bg-background p-3"
              >
                <div className="grid size-10 flex-none place-items-center rounded-md bg-muted">
                  <FileVideo aria-hidden="true" className="size-5" />
                </div>
                <div className="grid min-w-0 flex-1 gap-0.5">
                  <span className="truncate text-sm font-medium">{file.name}</span>
                  <span className="text-sm text-muted-foreground">{formatFileSize(file.size)}</span>
                </div>
                <button
                  type="button"
                  className="rounded-md border px-3 py-1.5 text-sm"
                  onClick={() => {
                    setFile(null);
                    setUploadError(null);
                    if (inputRef.current) inputRef.current.value = "";
                  }}
                >
                  Remove
                </button>
              </div>
            )}
            {uploadError && (
              <p role="alert" className="text-sm text-destructive">
                {uploadError}
              </p>
            )}
          </div>

          {settings.isPending && <p className="text-sm text-muted-foreground">Loading settings…</p>}
          {settings.isError && (
            <p role="alert" className="text-sm text-destructive">
              Couldn't load settings from the server.
            </p>
          )}
          {catalog && (
            <SettingsForm
              catalog={catalog}
              values={current}
              errors={errors}
              onChange={(key, value) =>
                setValues({ ...(values ?? initialValues(catalog)), [key]: value })
              }
            />
          )}

          <div className="flex flex-wrap items-center gap-4 rounded-xl border border-border bg-card px-5 py-4">
            <p className="min-w-[260px] flex-1 text-sm text-muted-foreground">{helperText}</p>
            <button
              type="button"
              disabled={blocker !== null}
              onClick={() => {
                if (blocker !== null || !file || !catalog) return;
                submit.mutate(
                  { file, settings: buildOverrides(catalog, current) },
                  { onSuccess: (job) => navigate(`/jobs/${job.id}`) },
                );
              }}
              className="rounded-md bg-primary px-4 py-2 text-sm font-medium text-primary-foreground disabled:opacity-50"
            >
              Start job
            </button>
            {submit.isError && (
              <p role="alert" className="w-full text-sm text-destructive">
                {submit.error.message}
              </p>
            )}
          </div>
        </div>

        <aside className="flex flex-col gap-4 rounded-xl border border-border bg-card p-5 lg:sticky lg:top-[calc(var(--topbar-h)+24px)]">
          <h2 className="text-sm font-semibold text-muted-foreground">Server devices</h2>
          {health.data && (
            <section aria-label="Server devices" className="flex flex-col gap-1 text-sm">
              <p>{`Detection: ${health.data.devices.detection}`}</p>
              <p>{`OCR: ${health.data.devices.ocr}`}</p>
              {health.data.warnings.map((warning) => (
                <p key={warning} role="status" className="text-destructive">
                  {warning}
                </p>
              ))}
            </section>
          )}
        </aside>
      </div>
    </section>
  );
}
