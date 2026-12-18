import type { Job, JobStatus } from "@/api/types";

/** The status kind a History row renders, including the done-with-warning case. */
export type HistoryStatusKind =
  | "queued"
  | "running"
  | "finalizing"
  | "done"
  | "warning"
  | "failed"
  | "cancelled";

/** One History table row, derived from a public job. */
export interface HistoryRow {
  id: string;
  fileName: string;
  submitted: string;
  statusKind: HistoryStatusKind;
  statusLabel: string;
  /** Percent for running and cancelled jobs, "exports" while finalizing, otherwise null. */
  detail: string | null;
  canDelete: boolean;
  deleteBlockedReason: string | null;
}

const STATUS_LABEL: Record<HistoryStatusKind, string> = {
  queued: "Queued",
  running: "Running",
  finalizing: "Finalizing",
  done: "Done",
  warning: "Done with warning",
  failed: "Failed",
  cancelled: "Cancelled",
};

const DELETE_BLOCKED: Partial<Record<HistoryStatusKind, string>> = {
  queued: "Queued jobs can't be deleted. Open the job and cancel it first.",
  running: "Running jobs can't be deleted. Cancel the job first, or wait for it to finish.",
  finalizing: "Running jobs can't be deleted. Cancel the job first, or wait for it to finish.",
};

/** Format an ISO-8601 timestamp as "YYYY-MM-DD HH:mm UTC" so every reader sees the same time. */
export function formatSubmitted(iso: string): string {
  const date = new Date(iso);
  const pad = (value: number) => String(value).padStart(2, "0");
  return `${date.getUTCFullYear()}-${pad(date.getUTCMonth() + 1)}-${pad(date.getUTCDate())} ${pad(
    date.getUTCHours(),
  )}:${pad(date.getUTCMinutes())} UTC`;
}

/** The status kind a job shows: running splits into finalizing, done splits into warning. */
export function statusKindOf(status: JobStatus, phase: Job["phase"], warnings: string[]): HistoryStatusKind {
  if (status === "running") {
    return phase === "finalizing" ? "finalizing" : "running";
  }
  if (status === "done") {
    return warnings.length > 0 ? "warning" : "done";
  }
  return status;
}

function percentDetail(job: Job): string | null {
  const progress = job.progress;
  if (!progress || progress.total <= 0) return null;
  return `${Math.round((progress.frame / progress.total) * 100)}%`;
}

/** Map a public job to one History row. Delete is refused for queued and active jobs. */
export function toHistoryRow(job: Job): HistoryRow {
  const statusKind = statusKindOf(job.status, job.phase, job.warnings);
  let detail: string | null = null;
  if (statusKind === "running" || statusKind === "cancelled") detail = percentDetail(job);
  if (statusKind === "finalizing") detail = "exports";
  const canDelete = !(statusKind === "queued" || statusKind === "running" || statusKind === "finalizing");
  return {
    id: job.id,
    fileName: job.source_filename,
    submitted: formatSubmitted(job.created_at),
    statusKind,
    statusLabel: STATUS_LABEL[statusKind],
    detail,
    canDelete,
    deleteBlockedReason: canDelete ? null : (DELETE_BLOCKED[statusKind] ?? null),
  };
}
