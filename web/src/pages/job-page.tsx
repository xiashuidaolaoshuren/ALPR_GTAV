import { useState } from "react";
import { useParams } from "react-router";

import { useCancelJob, useJob } from "@/api/hooks";
import type { JobPhase, Progress } from "@/api/types";
import { useJobEvents } from "@/api/use-job-events";
import { StatusBadge } from "@/components/status-badge";
import { ResultsView } from "@/components/results/results-view";
import { apiSource } from "@/components/results/results-source";
import { statusKindOf } from "@/lib/job-status";
import { formatSubmitted } from "@/pages/history/history-vm";
import { canCancel, jobViewState } from "@/pages/job/job-view-state";
import { toJobStats } from "@/pages/job/job-stats";

/** Job page: live progress and recognized tracks. Cancel dialog and terminal states arrive in later steps. */
export function JobPage() {
  const { id = "" } = useParams();
  const job = useJob(id);
  const live = useJobEvents(id);
  const progress: Progress | null = live.progress ?? job.data?.progress ?? null;
  const percent = progress && progress.total > 0 ? (progress.frame / progress.total) * 100 : 0;
  const phase: JobPhase | null = live.phase ?? job.data?.phase ?? null;
  const view = job.data ? jobViewState({ status: job.data.status, phase }) : "processing";
  const [confirming, setConfirming] = useState(false);
  const cancel = useCancelJob(id);

  return (
    <section className="flex flex-col gap-6">
      <div className="flex items-center justify-between gap-4">
        <div className="flex min-w-0 flex-col gap-1">
          <div className="flex min-w-0 flex-wrap items-center gap-3">
            <h1 className="text-xl font-semibold">{job.data?.source_filename ?? "Job"}</h1>
            {job.data && <StatusBadge kind={statusKindOf(job.data.status, phase, job.data.warnings)} />}
          </div>
          {job.data && (
            <p className="font-mono text-sm text-muted-foreground">
              {`${job.data.id} · submitted ${formatSubmitted(job.data.created_at)}`}
            </p>
          )}
        </div>
        {view !== "done" && view !== "failed" && view !== "cancelled" && (
          <button
            type="button"
            disabled={!canCancel(view)}
            onClick={() => setConfirming(true)}
            className="rounded-md border border-destructive px-3 py-1.5 text-sm text-destructive disabled:opacity-50"
          >
            Cancel job
          </button>
        )}
      </div>

      {confirming && (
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
              onClick={() => {
                setConfirming(false);
                cancel.mutate();
              }}
              className="rounded-md bg-destructive px-3 py-1.5 text-sm text-white"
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

      {view === "done" && job.data && (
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

      {view === "done" && job.data && <ResultsView source={apiSource(job.data)} />}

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
    </section>
  );
}
