import { useEffect, useRef, useState } from "react";

import type { ResultsSource } from "@/components/results/results-source";
import "@/components/results/results.css";

interface MenuEntry {
  label: string;
  href: string | null;
  filename: string;
}

/** Download menu for a finished job's exports and annotated video. */
export function DownloadMenu({ source, hasVideo }: { source: ResultsSource; hasVideo: boolean }) {
  const [open, setOpen] = useState(false);
  const buttonRef = useRef<HTMLButtonElement>(null);
  const wrapRef = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (!open) return;
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key !== "Escape") return;
      setOpen(false);
      buttonRef.current?.focus();
    };
    const onPointerDown = (event: MouseEvent) => {
      if (wrapRef.current?.contains(event.target as Node)) return;
      setOpen(false);
    };
    document.addEventListener("keydown", onKeyDown);
    document.addEventListener("mousedown", onPointerDown);
    return () => {
      document.removeEventListener("keydown", onKeyDown);
      document.removeEventListener("mousedown", onPointerDown);
    };
  }, [open]);
  const videoFilename = source.job.video_info?.output ?? "";
  const entries: MenuEntry[] = [
    { label: "Summary CSV", href: source.urls.summaryCsv, filename: "summary.csv" },
    { label: "Detailed per-frame JSON", href: source.urls.platesJson, filename: "plates.json" },
    { label: "Detailed per-frame CSV", href: source.urls.platesCsv, filename: "plates.csv" },
    {
      label: "Annotated video",
      href: hasVideo ? source.urls.video : null,
      filename: videoFilename,
    },
  ];

  return (
    <div
      className="relative"
      ref={wrapRef}
      onBlur={(event) => {
        if (!event.currentTarget.contains(event.relatedTarget as Node | null)) setOpen(false);
      }}
    >
      <button
        ref={buttonRef}
        type="button"
        aria-haspopup="menu"
        aria-expanded={open}
        onClick={() => setOpen((value) => !value)}
        className="rounded-md border px-3 py-1.5 text-sm"
      >
        Download
      </button>
      {open && (
        <div role="menu" className="rv-menu">
          {entries.map((entry) =>
            entry.href === null ? (
              <span
                key={entry.label}
                role="menuitem"
                aria-disabled="true"
                className="rv-menu-item"
              >
                {entry.label}
              </span>
            ) : (
              <a
                key={entry.label}
                role="menuitem"
                href={entry.href}
                download={entry.filename}
                onClick={() => setOpen(false)}
                className="rv-menu-item"
              >
                {entry.label}
              </a>
            ),
          )}
        </div>
      )}
    </div>
  );
}
