import type { HealthReport, ImageResult, Job, SettingsCatalog } from "@/api/types";

/** An HTTP failure from the ALPR server, with the status and a readable message. */
export class ApiError extends Error {
  readonly status: number;
  /** The server's stable top-level error code, or null when the body has none. */
  readonly code: string | null;

  constructor(status: number, message: string, code: string | null = null) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.code = code;
  }
}

/** Read FastAPI's `detail` (a string, or a list of validation objects) and any top-level `code`. */
async function errorDetails(
  response: Response,
): Promise<{ message: string; code: string | null }> {
  let code: string | null = null;
  try {
    const body = (await response.json()) as { detail?: unknown; code?: unknown };
    if (typeof body.code === "string") {
      code = body.code;
    }
    if (typeof body.detail === "string") {
      return { message: body.detail, code };
    }
    if (Array.isArray(body.detail)) {
      const message = body.detail
        .map((item: { msg?: unknown }) => String(item.msg ?? item))
        .join("; ");
      return { message, code };
    }
  } catch {
    // Not JSON: fall through to the status text.
  }
  return { message: response.statusText || `HTTP ${response.status}`, code: null };
}

/** Fetch a same-origin API path and parse the JSON body, or throw ApiError. */
export async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(path, init);
  if (!response.ok) {
    const { message, code } = await errorDetails(response);
    throw new ApiError(response.status, message, code);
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
  detectImage: (file: File) => {
    const form = new FormData();
    form.append("file", file);
    return request<ImageResult>("/api/images", { method: "POST", body: form });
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
