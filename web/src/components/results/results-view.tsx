import { useRef, useState, type KeyboardEvent } from "react";

import { DownloadMenu } from "@/components/results/download-menu";
import type { ResultsSource } from "@/components/results/results-source";
import { toResultsViewModel, type ResultRow } from "@/components/results/results-vm";
import "@/components/results/results.css";

/** Shared Results view for a finished job: recognized tracks plus the annotated video. */
export function ResultsView({ source }: { source: ResultsSource }) {
  const vm = toResultsViewModel(source.job);
  const videoRef = useRef<HTMLVideoElement>(null);
  const rowRefs = useRef<Map<number, HTMLTableRowElement>>(new Map());
  const [selected, setSelected] = useState<number | null>(null);
  const [tryAnyway, setTryAnyway] = useState(false);

  const hasVideo = Boolean(source.job.video_info?.output);
  const browserWarning = source.job.warnings.some((warning) =>
    warning.includes("may not play in browsers"),
  );
  const veiled = browserWarning && !tryAnyway;

  if (source.job.status === "cancelled") {
    return (
      <section aria-label="Results" className="flex flex-col gap-2">
        <p className="text-sm font-medium">Cancelled</p>
        <p className="text-sm text-muted-foreground">
          Partial results were discarded, so there is no results table and nothing to download.
        </p>
      </section>
    );
  }

  function select(row: ResultRow) {
    if (!hasVideo) return;
    setSelected(row.trackId);
    if (videoRef.current) {
      videoRef.current.currentTime = row.bestSec;
    }
  }

  function onRowKeyDown(event: KeyboardEvent<HTMLTableRowElement>, index: number) {
    const step = event.key === "ArrowDown" ? 1 : event.key === "ArrowUp" ? -1 : 0;
    if (step === 0) return;
    event.preventDefault();
    const next = vm.rows[index + step];
    if (!next) return;
    select(next);
    rowRefs.current.get(next.trackId)?.focus();
  }

  const count = vm.rows.length;

  return (
    <section aria-labelledby="res-title" className="rv-results">
      <div className="rv-bar">
        <h2 id="res-title" className="rv-bar-title">
          Results
        </h2>
        <span className="rv-count">{`${count} ${count === 1 ? "track" : "tracks"}`}</span>
        <span className="rv-bar-fill" />
        <DownloadMenu source={source} hasVideo={hasVideo} />
      </div>

      {!hasVideo && (
        <p role="alert" className="rv-alert">
          Done with warning: annotated video could not be created. Tracks and data exports are
          still available.
        </p>
      )}

      <div className="rv-grid">
        <section className="rv-player" aria-label="Annotated video">
          {hasVideo ? (
            <div className="rv-frame">
              <video ref={videoRef} src={source.urls.video} controls />
              {veiled && (
                <div className="rv-veil">
                  <p className="rv-veil-title">This video may not play in your browser</p>
                  <p className="rv-veil-text">
                    It was encoded without FFmpeg. Download it to watch in a desktop player, or try
                    playing it here.
                  </p>
                  <div className="rv-veil-actions">
                    <button
                      type="button"
                      onClick={() => setTryAnyway(true)}
                      className="rounded-md border px-3 py-1.5 text-sm"
                    >
                      Try playing anyway
                    </button>
                  </div>
                </div>
              )}
            </div>
          ) : (
            <div className="rv-unavailable">
              <p>Annotated video unavailable</p>
            </div>
          )}
          <p className="rv-hint">
            {hasVideo
              ? "Select a track to jump to its best reading."
              : "Seeking is unavailable because the annotated video couldn't be created."}
          </p>
        </section>

        <section className="rv-tracks" aria-labelledby="rt-title">
          <div className="rv-tracks-head">
            <h3 id="rt-title" className="rv-tracks-title">
              Recognized tracks
            </h3>
            <p className="rv-tracks-desc">
              {count === 0
                ? "One row per tracked vehicle."
                : hasVideo
                  ? "Select a row to jump to its best reading. Use ↑ ↓ to move."
                  : "Seeking is unavailable for this job."}
            </p>
          </div>
          {count === 0 ? (
            <div className="rv-empty">
              <p className="font-medium">No plates recognized</p>
              <p className="text-sm text-muted-foreground">
                The job finished normally, but no reading passed the confidence thresholds and plate
                format.
              </p>
            </div>
          ) : (
            <div className="rv-scroll">
              <table className={`rv-table ${hasVideo ? "" : "is-locked"}`}>
                <caption className="sr-only">
                  Recognized tracks. Select a row to seek the video to that track&apos;s best reading.
                </caption>
                <thead>
                  <tr>
                    <th scope="col">Track ID</th>
                    <th scope="col">Plate</th>
                    <th scope="col">Confidence</th>
                    <th scope="col">Sighting start</th>
                    <th scope="col">Best reading at</th>
                  </tr>
                </thead>
                <tbody>
                  {vm.rows.map((row, index) => (
                    <tr
                      key={row.trackId}
                      ref={(node) => {
                        if (node) rowRefs.current.set(row.trackId, node);
                        else rowRefs.current.delete(row.trackId);
                      }}
                      tabIndex={0}
                      aria-current={selected === row.trackId ? "true" : undefined}
                      onClick={() => select(row)}
                      onKeyDown={(event) => onRowKeyDown(event, index)}
                      className="rv-row"
                    >
                      <td className="rv-mono">{`#${row.trackId}`}</td>
                      <td>
                        <div className="rv-plate">
                          <span className="rv-plate-text">{row.plate}</span>
                          {row.alsoTracks.length > 0 && (
                            <span className="rv-dup">
                              {`also track ${row.alsoTracks.map((id) => `#${id}`).join(", ")}`}
                            </span>
                          )}
                        </div>
                      </td>
                      <td>{`${row.confidencePct}%`}</td>
                      <td className="rv-mono">{`${row.sightingStartSec.toFixed(1)}s`}</td>
                      <td>
                        <span className="rv-mono">{`${row.bestSec.toFixed(1)}s`}</span>
                        <span className="rv-sub rv-mono">{`frame ${row.bestFrame}`}</span>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </section>
      </div>
    </section>
  );
}
