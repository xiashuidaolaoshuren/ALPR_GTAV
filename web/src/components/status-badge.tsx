import { AlertTriangle, CheckCircle2, CircleAlert, CircleSlash, Loader2, Clock } from "lucide-react";

import { cn } from "@/lib/utils";
import type { HistoryStatusKind } from "@/pages/history/history-vm";

type Tone = "muted" | "info" | "ok" | "warn" | "danger";

const BADGE: Record<HistoryStatusKind, { label: string; tone: Tone; icon: typeof Clock }> = {
  queued: { label: "Queued", tone: "muted", icon: Clock },
  running: { label: "Running", tone: "info", icon: Loader2 },
  finalizing: { label: "Finalizing", tone: "info", icon: Loader2 },
  done: { label: "Done", tone: "ok", icon: CheckCircle2 },
  warning: { label: "Done with warning", tone: "warn", icon: AlertTriangle },
  failed: { label: "Failed", tone: "danger", icon: CircleAlert },
  cancelled: { label: "Cancelled", tone: "muted", icon: CircleSlash },
};

const TONE_CLASS: Record<Tone, string> = {
  muted: "bg-muted text-muted-foreground border-border",
  info: "bg-[var(--info-bg)] text-[var(--info-fg)] border-[var(--info-border)]",
  ok: "bg-[var(--ok-bg)] text-[var(--ok-fg)] border-[var(--ok-border)]",
  warn: "bg-[var(--warn-bg)] text-[var(--warn-fg)] border-[var(--warn-border)]",
  danger: "bg-[var(--danger-bg)] text-[var(--danger-fg)] border-[var(--danger-border)]",
};

/** Status pill shared by History rows and the Job header. */
export function StatusBadge({ kind }: { kind: HistoryStatusKind }) {
  const { label, tone, icon: Icon } = BADGE[kind];
  return (
    <span
      data-tone={tone}
      className={cn(
        "inline-flex h-[22px] items-center gap-1.5 rounded-md border px-2 text-xs font-medium whitespace-nowrap",
        TONE_CLASS[tone],
      )}
    >
      <Icon aria-hidden="true" className="size-3" />
      <span>{label}</span>
    </span>
  );
}
