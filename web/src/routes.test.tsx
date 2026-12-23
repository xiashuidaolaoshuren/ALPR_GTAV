import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render, screen } from "@testing-library/react";
import { createMemoryRouter, RouterProvider } from "react-router";
import { beforeEach, describe, expect, it, vi } from "vitest";

import { buildRoutes, type AppMode } from "@/routes";
import { FakeEventSource } from "@/test/fake-event-source";
import { jsonResponse, stubFetch } from "@/test/fetch";

beforeEach(() => {
  FakeEventSource.reset();
  vi.stubGlobal("EventSource", FakeEventSource);
});

function renderAt(path: string, mode: AppMode = "live") {
  const router = createMemoryRouter(buildRoutes(mode), { initialEntries: [path] });
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  return render(
    <QueryClientProvider client={client}>
      <RouterProvider router={router} />
    </QueryClientProvider>,
  );
}

describe("live routes", () => {
  it.each([
    ["/", "New job"],
    ["/jobs/abc123", "Job"],
    ["/history", "History"],
    ["/image", "Image"],
  ])("renders %s as the %s page", (path, heading) => {
    renderAt(path);
    expect(screen.getByRole("heading", { level: 1, name: heading })).toBeInTheDocument();
  });

  it("shows the not-found page for unknown paths", () => {
    renderAt("/nope");
    expect(screen.getByRole("heading", { level: 1, name: "Page not found" })).toBeInTheDocument();
  });
});

describe("demo routes", () => {
  const DEMO_HEADING = "Plate recognition on GTA V footage";

  beforeEach(() => {
    stubFetch({ "GET /samples/index.json": () => jsonResponse(200, []) });
  });

  it("renders only the Demo page at the root", () => {
    renderAt("/", "demo");
    expect(screen.getByRole("heading", { level: 1, name: DEMO_HEADING })).toBeInTheDocument();
  });

  it("redirects live-only paths to the Demo page", async () => {
    renderAt("/history", "demo");
    expect(await screen.findByRole("heading", { level: 1, name: DEMO_HEADING })).toBeInTheDocument();
    expect(screen.queryByRole("heading", { name: "History" })).not.toBeInTheDocument();
  });
});
