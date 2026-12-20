import type { StreamStatus } from "@/api/events";
import type { Job, JobPhase, JobStatus, Progress } from "@/api/types";
import { jobLifecycle, statusKindOf, type JobStatusKind } from "@/lib/job-status";

export type JobView = "queued" | "processing" | "finalizing" | "done" | "failed" | "cancelled";
export type JobScreen = JobView | "loading";

/** One branch point for the Job page: finalizing is separate from 100% frames. */
export function jobViewState(input: { status: JobStatus; phase: JobPhase | null }): JobView {
  const lifecycle = jobLifecycle(input.status, input.phase);
  return lifecycle === "running" ? "processing" : lifecycle;
}

/** Reconcile REST and live job snapshots for the Job page. */
export function resolveJobView(input: {
  job: Job | undefined;
  liveStatus: StreamStatus;
  livePhase: JobPhase | null;
  liveProgress: Progress | null;
}): { view: JobScreen; progress: Progress | null; kind: JobStatusKind | null; canCancel: boolean } {
  const { job, liveStatus, livePhase, liveProgress } = input;
  if (!job) {
    return { view: "loading", progress: liveProgress, kind: null, canCancel: false };
  }
  if (job.status === "done" || job.status === "failed" || job.status === "cancelled") {
    return {
      view: job.status,
      progress: job.progress,
      kind: statusKindOf(job.status, null, job.warnings),
      canCancel: false,
    };
  }
  if (liveStatus === "done" || liveStatus === "failed" || liveStatus === "cancelled") {
    return {
      view: liveStatus,
      progress: liveProgress ?? job.progress,
      kind: liveStatus,
      canCancel: false,
    };
  }
  const restFinalizing = job.status === "running" && job.phase === "finalizing";
  const finalizing = job.status === "running" && (restFinalizing || livePhase === "finalizing");
  if (finalizing) {
    const restProgress = job.progress;
    const progress =
      liveProgress?.phase === "finalizing"
        ? liveProgress
        : restFinalizing || restProgress?.phase === "finalizing"
          ? restProgress
          : liveProgress ?? restProgress;
    return { view: "finalizing", progress, kind: "finalizing", canCancel: false };
  }
  const view = jobViewState(job);
  return {
    view,
    progress: liveProgress ?? job.progress,
    kind: statusKindOf(job.status, job.phase, []),
    canCancel: canCancel(view),
  };
}

/** Cancel is offered only while frames are still being processed. */
export function canCancel(view: JobView): boolean {
  return view === "queued" || view === "processing";
}
