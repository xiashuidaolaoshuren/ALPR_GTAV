import { afterEach, vi } from "vitest";

/** Build a JSON HTTP response for a stubbed fetch route. */
export function jsonResponse(status: number, body: unknown): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json" },
  });
}

/** Return a fresh response for one method-and-path route. */
export type FetchHandler = (init?: RequestInit) => Response | Promise<Response>;

/** One outgoing fetch recorded by {@link stubFetch}. */
export interface RecordedRequest {
  path: string;
  method: string;
  init?: RequestInit;
}

function requestPath(input: RequestInfo | URL): string {
  if (typeof input === "string") return input;
  if (input instanceof URL) return input.href;
  return input.url;
}

/** Route stubbed fetches by "METHOD /path" and clean up globals after each test. */
export function stubFetch(routes: Record<string, FetchHandler>): RecordedRequest[] {
  const calls: RecordedRequest[] = [];
  vi.stubGlobal(
    "fetch",
    vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const path = requestPath(input);
      const method = (init?.method ?? "GET").toUpperCase();
      calls.push({ path, method, init });
      const handler = routes[`${method} ${path}`];
      if (!handler) {
        throw new Error(`Unexpected fetch: ${method} ${path}`);
      }
      return handler(init);
    }),
  );
  return calls;
}

afterEach(() => {
  vi.unstubAllGlobals();
});
