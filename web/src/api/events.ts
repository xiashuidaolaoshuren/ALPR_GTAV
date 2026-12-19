import type { JobEvent, Progress, TrackSummary } from "@/api/types";

export type StreamStatus =
  | "connecting"
  | "streaming"
  | "reconnecting"
  | "done"
  | "cancelled"
  | "failed";

export interface JobEventState {
  status: StreamStatus;
  progress: Progress | null;
  rows: TrackSummary[];
  logs: string[];
  lastId: number;
  error: string | null;
}

export function initialJobEvents(): JobEventState {
  return {
    status: "connecting",
    progress: null,
    rows: [],
    logs: [],
    lastId: 0,
    error: null,
  };
}

/** Apply one server event to the job state. Pure; returns the same object for no-ops. */
export function reduceJobEvent(state: JobEventState, event: JobEvent): JobEventState {
  if (event.id <= state.lastId) {
    return state;
  }
  // Any applied event proves the stream is live again after a reconnect.
  const live: StreamStatus =
    state.status === "connecting" || state.status === "reconnecting"
      ? "streaming"
      : state.status;
  if (event.type === "progress") {
    return {
      ...state,
      status: "streaming",
      progress: event.data as Progress,
      lastId: event.id,
    };
  }
  if (event.type === "plate") {
    const row = event.data as TrackSummary;
    const index = state.rows.findIndex((r) => r.track_id === row.track_id);
    const rows =
      index === -1
        ? [...state.rows, row]
        : state.rows.map((r, i) => (i === index ? row : r));
    return { ...state, status: live, rows, lastId: event.id };
  }
  if (event.type === "log") {
    const { message } = event.data as { message: string };
    return { ...state, status: live, logs: [...state.logs, message], lastId: event.id };
  }
  if (event.type === "done") {
    const { status } = event.data as { status: string };
    if (status === "cancelled") {
      return {
        ...state,
        status: "cancelled",
        rows: [],
        logs: [],
        lastId: event.id,
      };
    }
    return { ...state, status: "done", lastId: event.id };
  }
  if (event.type === "error") {
    const { message } = event.data as { message: string };
    return { ...state, status: "failed", error: message, lastId: event.id };
  }
  return state;
}
