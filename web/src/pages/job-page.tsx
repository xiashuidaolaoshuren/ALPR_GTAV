import { useEffect, useState } from "react";
import { useParams } from "react-router";

import { useCancelJob, useJob } from "@/api/hooks";
import { useJobEvents } from "@/api/use-job-events";
import { StatusBadge } from "@/components/status-badge";
import { ResultsView } from "@/components/results/results-view";
import { apiSource } from "@/components/results/results-source";
import { formatSubmitted } from "@/pages/history/history-vm";
import { resolveJobView } from "@/pages/job/job-view-state";
import { toJobStats } from "@/pages/job/job-stats";

/** Job page: live progress, recognized tracks, and a finished job's results. */
export function JobPage() {
  const { id = "" } = useParams();
  const job = useJob(id);
  const live = useJobEvents(id);
  const resolved = resolveJobView({
    job: job.data,
    liveStatus: live.status,
    livePhase: live.phase,
    liveProgress: live.progress,
  });
  const { view, progress } = resolved;
  const percent = progress && progress.total > 0 ? (progress.frame / progress.total) * 100 : 0;
  const showLog = view === "processing" || view === "finalizing";
  const [confirming, setConfirming] = useState(false);
  const cancel = useCancelJob(id);
  const cancelAvailable = resolved.canCancel;
  const showConfirming = confirming && cancelAvailable;

  useEffect(() => {
    if (!cancelAvailable) setConfirming(false);
  }, [cancelAvailable]);

  return (
    <section className="flex flex-col gap-6">
      <div className="flex items-center justify-between gap-4">
        <div className="flex min-w-0 flex-col gap-1">
          <div className="flex min-w-0 flex-wrap items-center gap-3">
            <h1 className="text-xl font-semibold">{job.data?.source_filename ?? "Job"}</h1>
            {job.data && resolved.kind && <StatusBadge kind={resolved.kind} />}
          </div>
          {job.data && (
            <p className="font-mono text-sm text-muted-foreground">
              {`${job.data.id} · submitted ${formatSubmitted(job.data.created_at)}`}
            </p>
          )}
        </div>
        {(view === "queued" || view === "processing" || view === "finalizing") && (
          <button
            type="button"
            disabled={!cancelAvailable}
            onClick={() => {
              if (cancelAvailable) setConfirming(true);
            }}
            className="rounded-md border border-destructive px-3 py-1.5 text-sm text-destructive disabled:opacity-50"
          >
            Cancel job
          </button>
        )}
      </div>

      {showConfirming && (
        <div role="alertdialog" aria-modal="true" aria-label="Discard this job?" className="rounded-md border p-4">
          <p className="text-sm">
            Partial results will be discarded. The tracks recognized so far can't be recovered.
          </p>
          <div className="mt-3 flex gap-2">
            <button type="button" onClick={() => setConfirming(false)} className="rounded-md border px-3 py-1.5 text-sm">
              Keep running
            </button>
            <button
              type="button"
              disabled={!cancelAvailable}
              onClick={() => {
                if (!cancelAvailable) return;
                setConfirming(false);
                cancel.mutate();
              }}
              className="rounded-md bg-destructive px-3 py-1.5 text-sm text-white disabled:opacity-50"
            >
              Discard and cancel
            </button>
          </div>
        </div>
      )}

      {cancel.isError && (
        <p role="alert" className="text-sm text-destructive">
          {cancel.error.message}
        </p>
      )}

      {view === "finalizing" && (
        <p className="text-sm font-medium">Finalizing video and exports</p>
      )}
      {view === "failed" && (
        <p
          role="alert"
          className="m-0 whitespace-pre-wrap break-words rounded-md border border-[var(--danger-border)] bg-[var(--danger-bg)] px-4 py-3 font-mono text-sm text-[var(--danger-fg)]"
        >
          {job.data?.error}
        </p>
      )}

      {job.data?.status === "done" && (
        <dl className="grid grid-cols-1 gap-px overflow-hidden rounded-lg border border-border bg-border sm:grid-cols-3">
          {[
            ["Tracks recognized", toJobStats(job.data).tracks],
            ["Frames processed", toJobStats(job.data).frames],
            ["Video length", toJobStats(job.data).length],
          ].map(([label, value]) => (
            <div key={label} className="grid gap-0.5 bg-card p-3">
              <dt className="text-xs font-medium text-muted-foreground">{label}</dt>
              <dd className="font-mono text-base font-medium tabular-nums">{value}</dd>
            </div>
          ))}
        </dl>
      )}

      {progress && view !== "done" && (
        <div className="flex flex-col gap-2">
          <p className="text-2xl font-semibold tabular-nums">{`${percent.toFixed(1)}%`}</p>
          <div
            role="progressbar"
            aria-label="Job progress"
            aria-valuemin={0}
            aria-valuemax={100}
            aria-valuenow={Math.round(percent)}
            className="h-2.5 w-full overflow-hidden rounded-full bg-[var(--track)]"
          >
            <div className="h-full bg-primary" style={{ width: `${percent}%` }} />
          </div>
          <p className="text-sm text-muted-foreground">
            {`${progress.frame} / ${progress.total} frames`}
          </p>
          <p className="text-sm">{`${progress.fps.toFixed(1)} fps`}</p>
        </div>
      )}

      {view !== "failed" && view !== "cancelled" && view !== "done" && (
      <section aria-label="Recognized tracks" className="flex flex-col gap-2">
        <h2 className="text-lg font-semibold">Recognized tracks</h2>
        <table className="w-full text-sm">
          <tbody>
            {live.rows.map((row) => (
              <tr key={row.track_id}>
                <td className="font-mono">{`#${row.track_id}`}</td>
                <td className="font-mono">{row.text}</td>
                <td>{`${(row.confidence * 100).toFixed(1)}%`}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </section>
      )}

      {job.data?.status === "done" && <ResultsView source={apiSource(job.data)} />}

      {showLog && (
        <section aria-label="Job log" className="overflow-hidden rounded-xl border border-border bg-card">
          <h2 className="border-b border-border px-5 py-3 text-sm font-semibold">Log</h2>
          <pre
            role="log"
            className="m-0 max-h-[260px] overflow-auto whitespace-pre-wrap break-words bg-muted px-5 py-3 font-mono text-xs leading-[1.7]"
          >
            {live.logs.map((line, index) => (
              <span key={index} className="block">
                {line}
              </span>
            ))}
          </pre>
        </section>
      )}
    </section>
  );
}
