import { useQuery } from "@tanstack/react-query";

import { request } from "@/api/client";
import type { Job } from "@/api/types";

/** Folder of the static demo samples, under the build's base path. */
export function samplesBase(): string {
  return `${import.meta.env.BASE_URL}samples`;
}

/** The sample index. It is shipped with the build, so it never goes stale. */
export function useSampleIndex() {
  return useQuery({
    queryKey: ["samples", "index"],
    queryFn: () => request<Job[]>(`${samplesBase()}/index.json`),
    staleTime: Infinity,
  });
}

/** One sample's completed job detail, fetched only when it is selected. */
export function useSampleDetail(id: string | undefined) {
  return useQuery({
    queryKey: ["samples", "detail", id],
    queryFn: () => request<Job>(`${samplesBase()}/${id}/job.json`),
    enabled: id !== undefined,
    staleTime: Infinity,
  });
}
