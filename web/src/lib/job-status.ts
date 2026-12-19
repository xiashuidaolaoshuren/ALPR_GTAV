import type { JobPhase, JobStatus } from "@/api/types";

/** Shared lifecycle status, splitting a running job into processing and finalizing. */
export type JobLifecycle =
  | "queued"
  | "running"
  | "finalizing"
  | "done"
  | "failed"
  | "cancelled";

/** The status kind shown by the badge, including done with warnings. */
export type JobStatusKind = JobLifecycle | "warning";

/** Map a job's status and phase to one lifecycle value. */
export function jobLifecycle(status: JobStatus, phase: JobPhase | null): JobLifecycle {
  if (status === "running") {
    return phase === "finalizing" ? "finalizing" : "running";
  }
  return status;
}

/** The status kind a job shows: finalizing splits from running, warnings split from done. */
export function statusKindOf(
  status: JobStatus,
  phase: JobPhase | null,
  warnings: string[],
): JobStatusKind {
  const lifecycle = jobLifecycle(status, phase);
  if (lifecycle === "done" && warnings.length > 0) {
    return "warning";
  }
  return lifecycle;
}
