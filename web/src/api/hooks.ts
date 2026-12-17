import { useQuery } from "@tanstack/react-query";

import { api } from "@/api/client";
import type { Job } from "@/api/types";

const ACTIVE_POLL_MS = 2000;

/** Poll a job only while it can still change; terminal jobs are fetched once. */
export function jobRefetchInterval(job: Pick<Job, "status"> | undefined): number | false {
  if (job === undefined) {
    return ACTIVE_POLL_MS;
  }
  return job.status === "queued" || job.status === "running" ? ACTIVE_POLL_MS : false;
}

export function useHealth() {
  return useQuery({ queryKey: ["health"], queryFn: api.health });
}

/** Settings are a startup snapshot on the server, so they never go stale. */
export function useSettings() {
  return useQuery({ queryKey: ["settings"], queryFn: api.settings, staleTime: Infinity });
}

export function useJobs() {
  return useQuery({ queryKey: ["jobs"], queryFn: api.listJobs });
}

export function useJob(id: string) {
  return useQuery({
    queryKey: ["job", id],
    queryFn: () => api.getJob(id),
    refetchInterval: (query) => jobRefetchInterval(query.state.data),
  });
}
