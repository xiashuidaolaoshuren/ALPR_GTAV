import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";

import { api } from "@/api/client";
import { jobKey, jobsKey } from "@/api/job-keys";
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

/** Poll the job list while any job can still change; a settled list is fetched once. */
export function jobsRefetchInterval(jobs: Pick<Job, "status">[] | undefined): number | false {
  if (jobs === undefined) {
    return false;
  }
  return jobs.some((job) => job.status === "queued" || job.status === "running")
    ? ACTIVE_POLL_MS
    : false;
}

export function useJobs() {
  return useQuery({
    queryKey: jobsKey,
    queryFn: api.listJobs,
    refetchInterval: (query) => jobsRefetchInterval(query.state.data),
  });
}

/** Submit a video; the job list is stale as soon as the server accepts it. */
export function useSubmitJob() {
  const client = useQueryClient();
  return useMutation({
    mutationFn: ({ file, settings }: { file: File; settings: Record<string, unknown> }) =>
      api.submitJob(file, settings),
    onSuccess: () => client.invalidateQueries({ queryKey: jobsKey }),
  });
}

/** Recognize plates in one image. It runs synchronously and touches no job cache. */
export function useDetectImage() {
  return useMutation({
    mutationFn: (file: File) => api.detectImage(file),
  });
}

/** Delete a finished job; the server refuses queued or running jobs. The list refreshes on success. */
export function useDeleteJob() {
  const client = useQueryClient();
  return useMutation({
    mutationFn: (id: string) => api.deleteJob(id),
    onSuccess: () => client.invalidateQueries({ queryKey: jobsKey }),
  });
}

/** Cancel a queued or processing job; the server rejects it once finalizing has started. */
export function useCancelJob(id: string) {
  const client = useQueryClient();
  return useMutation({
    mutationFn: () => api.cancelJob(id),
    onSuccess: (job) => {
      client.setQueryData(jobKey(id), job);
      void client.invalidateQueries({ queryKey: jobsKey });
    },
  });
}

export function useJob(id: string) {
  return useQuery({
    queryKey: jobKey(id),
    queryFn: () => api.getJob(id),
    refetchInterval: (query) => jobRefetchInterval(query.state.data),
  });
}
