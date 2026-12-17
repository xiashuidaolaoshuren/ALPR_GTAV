import { useMemo, useState } from "react";
import { useNavigate } from "react-router";

import { useHealth, useSettings, useSubmitJob } from "@/api/hooks";
import { checkVideoFile, MAX_UPLOAD_BYTES } from "@/pages/new-job/check-file";
import { SettingsForm } from "@/pages/new-job/settings-form";
import { buildOverrides, initialValues } from "@/pages/new-job/settings-state";
import { validateSettings } from "@/pages/new-job/settings-validate";

const UPLOAD_ERRORS = {
  type: "Unsupported file type. Choose an MP4, AVI, MOV or MKV video.",
  size: `File is too large. The limit is ${MAX_UPLOAD_BYTES / 1_000_000} MB.`,
} as const;

/** New job page: the upload check and settings form now; start arrives in a later step. */
export function NewJobPage() {
  const settings = useSettings();
  const health = useHealth();
  const catalog = settings.data;
  const [values, setValues] = useState<Record<string, unknown> | null>(null);
  const [file, setFile] = useState<File | null>(null);
  const [uploadError, setUploadError] = useState<string | null>(null);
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

  return (
    <section className="flex flex-col gap-6">
      <h1 className="text-xl font-semibold">New job</h1>

      <div className="flex flex-col gap-2">
        <input
          type="file"
          accept=".mp4,.avi,.mov,.mkv,video/*"
          aria-label="Choose video file"
          onChange={(event) => chooseFile(event.target.files?.[0])}
        />
        {file && <p className="text-sm">Selected: {file.name}</p>}
        {uploadError && (
          <p role="alert" className="text-sm text-destructive">
            {uploadError}
          </p>
        )}
      </div>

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

      <div>
        <button
          type="button"
          disabled={!file || !catalog || submit.isPending || Object.keys(errors).length > 0}
          onClick={() => {
            if (!file || !catalog || Object.keys(errors).length > 0) return;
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
          <p role="alert" className="mt-2 text-sm text-destructive">
            {submit.error.message}
          </p>
        )}
      </div>
    </section>
  );
}
