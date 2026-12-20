/** Shared TanStack Query keys for the job list and one job. */
export const jobsKey = ["jobs"] as const;

/** Query key for one job's REST snapshot. */
export function jobKey(id: string) {
  return ["job", id] as const;
}
