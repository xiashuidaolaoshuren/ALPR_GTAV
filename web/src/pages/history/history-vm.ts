import type { Job } from "@/api/types";
import { statusKindOf, type JobStatusKind } from "@/lib/job-status";

/** One History table row, derived from a public job. */
export interface HistoryRow {
  id: string;
  fileName: string;
  submitted: string;
  statusKind: JobStatusKind;
  /** Percent for running and cancelled jobs, "exports" while finalizing, otherwise null. */
  detail: string | null;
  canDelete: boolean;
  deleteBlockedReason: string | null;
}

const DELETE_BLOCKED: Partial<Record<JobStatusKind, string>> = {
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
    detail,
    canDelete,
    deleteBlockedReason: canDelete ? null : (DELETE_BLOCKED[statusKind] ?? null),
  };
}
