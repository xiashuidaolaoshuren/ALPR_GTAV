import { useEffect, useState } from "react";
import { useQueryClient } from "@tanstack/react-query";

import { initialJobEvents, reduceJobEvent, type JobEventState } from "@/api/events";
import { jobKey, jobsKey } from "@/api/job-keys";
import type { JobEvent, JobEventType } from "@/api/types";

const EVENT_TYPES: JobEventType[] = ["progress", "plate", "log", "done", "error"];
const TERMINAL_TYPES: JobEventType[] = ["done", "error"];

/** Subscribe to one job's SSE stream and expose its live state. */
export function useJobEvents(jobId: string) {
  const [state, setState] = useState<JobEventState>(initialJobEvents);
  const queryClient = useQueryClient();

  useEffect(() => {
    setState(initialJobEvents());
    const source = new EventSource(`/api/jobs/${jobId}/events`);
    const listeners = EVENT_TYPES.map((type) => {
      const listener = (message: Event) => {
        const { lastEventId, data } = message as MessageEvent<string | undefined>;
        if (typeof data !== "string") {
          // A native connection error has no payload; a job error always does.
          // 0 is EventSource.CONNECTING: the browser is retrying on its own.
          if (type === "error" && source.readyState === 0) {
            setState((current) => ({ ...current, status: "reconnecting" }));
          }
          return;
        }
        const event: JobEvent = {
          id: Number(lastEventId),
          type,
          data: JSON.parse(data),
        };
        setState((current) => reduceJobEvent(current, event));
        if (TERMINAL_TYPES.includes(type)) {
          // The summary only arrives through GET /api/jobs/{id}, so refresh it.
          source.close();
          void queryClient.invalidateQueries({ queryKey: jobKey(jobId) });
          void queryClient.invalidateQueries({ queryKey: jobsKey });
        }
      };
      source.addEventListener(type, listener);
      return [type, listener] as const;
    });
    return () => {
      for (const [type, listener] of listeners) {
        source.removeEventListener(type, listener);
      }
      source.close();
    };
  }, [jobId, queryClient]);

  return {
    ...state,
    phase: state.progress?.phase ?? null,
    fps: state.progress?.fps ?? null,
  };
}
