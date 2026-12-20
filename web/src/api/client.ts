import type { HealthReport, Job, SettingsCatalog } from "@/api/types";

/** An HTTP failure from the ALPR server, with the status and a readable message. */
export class ApiError extends Error {
  readonly status: number;

  constructor(status: number, message: string) {
    super(message);
    this.name = "ApiError";
    this.status = status;
  }
}

/** Read FastAPI's `detail` (a string, or a list of validation objects) as one message. */
async function errorMessage(response: Response): Promise<string> {
  try {
    const body = (await response.json()) as { detail?: unknown };
    if (typeof body.detail === "string") {
      return body.detail;
    }
    if (Array.isArray(body.detail)) {
      return body.detail
        .map((item: { msg?: unknown }) => String(item.msg ?? item))
        .join("; ");
    }
  } catch {
    // Not JSON: fall through to the status text.
  }
  return response.statusText || `HTTP ${response.status}`;
}

/** Fetch a same-origin API path and parse the JSON body, or throw ApiError. */
export async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(path, init);
  if (!response.ok) {
    throw new ApiError(response.status, await errorMessage(response));
  }
  if (response.status === 204) {
    return undefined as T;
  }
  return (await response.json()) as T;
}

export const api = {
  health: () => request<HealthReport>("/api/health"),
  settings: () => request<SettingsCatalog>("/api/settings"),
  listJobs: () => request<Job[]>("/api/jobs"),
  getJob: (id: string) => request<Job>(`/api/jobs/${id}`),
  submitJob: (file: File, settings: Record<string, unknown>) => {
    const form = new FormData();
    form.append("file", file);
    if (Object.keys(settings).length > 0) {
      form.append("settings", JSON.stringify(settings));
    }
    return request<Job>("/api/jobs", { method: "POST", body: form });
  },
  cancelJob: (id: string) => request<Job>(`/api/jobs/${id}/cancel`, { method: "POST" }),
  deleteJob: (id: string) => request<void>(`/api/jobs/${id}`, { method: "DELETE" }),
  urls: {
    video: (id: string) => `/api/jobs/${id}/video`,
    summaryCsv: (id: string) => `/api/jobs/${id}/summary.csv`,
    platesJson: (id: string) => `/api/jobs/${id}/plates.json`,
    platesCsv: (id: string) => `/api/jobs/${id}/plates.csv`,
  },
};
