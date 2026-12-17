import type { JobPhase, JobStatus } from "@/api/types";

export type JobView = "queued" | "processing" | "finalizing" | "done" | "failed" | "cancelled";

/** One branch point for the Job page: finalizing is separate from 100% frames. */
export function jobViewState(input: { status: JobStatus; phase: JobPhase | null }): JobView {
  if (input.status === "queued") return "queued";
  if (input.status === "running") {
    return input.phase === "finalizing" ? "finalizing" : "processing";
  }
  return input.status;
}

/** Cancel is offered only while frames are still being processed. */
export function canCancel(view: JobView): boolean {
  return view === "queued" || view === "processing";
}
