import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";

import { StatusBadge } from "@/components/status-badge";
import type { HistoryStatusKind } from "@/pages/history/history-vm";

describe("StatusBadge", () => {
  it.each<[HistoryStatusKind, string, string]>([
    ["queued", "Queued", "muted"],
    ["cancelled", "Cancelled", "muted"],
    ["running", "Running", "info"],
    ["finalizing", "Finalizing", "info"],
    ["done", "Done", "ok"],
    ["warning", "Done with warning", "warn"],
    ["failed", "Failed", "danger"],
  ])("renders %s as %s with the %s tone", (kind, label, tone) => {
    render(<StatusBadge kind={kind} />);

    const badge = screen.getByText(label).closest("[data-tone]");
    expect(badge).toHaveAttribute("data-tone", tone);
  });
});
