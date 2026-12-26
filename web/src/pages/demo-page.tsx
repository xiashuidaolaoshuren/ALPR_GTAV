import "@/pages/demo/demo.css";

import { CircleCheck } from "lucide-react";
import { useRef, useState, type KeyboardEvent } from "react";

import { samplesBase, useSampleDetail, useSampleIndex } from "@/api/demo";
import type { Job } from "@/api/types";
import { ResultsView } from "@/components/results/results-view";
import { staticSource } from "@/components/results/results-source";

const LABELS: Record<string, string> = {
  "clear-day.mp4": "Clear day",
  "rainy-night.mp4": "Rainy night",
};

/** Human label for a sample, from its published file name. */
export function sampleLabel(job: Job): string {
  return LABELS[job.source_filename] ?? job.source_filename;
}

/** Clip length in seconds, from the frame count and frame rate. */
export function sampleSeconds(job: Job): number {
  const info = job.video_info;
  return info && info.fps > 0 ? info.total_frames / info.fps : 0;
}

/** Demo page: pick one preprocessed sample and view its completed results. */
export function DemoPage() {
  const index = useSampleIndex();
  const samples = index.data ?? [];
  const [chosenId, setChosenId] = useState<string | undefined>(undefined);
  const selected = samples.find((job) => job.id === chosenId) ?? samples[0];
  const detail = useSampleDetail(selected?.id);
  const radioRefs = useRef<Map<string, HTMLButtonElement>>(new Map());

  function choose(id: string) {
    setChosenId(id);
    radioRefs.current.get(id)?.focus();
  }

  /** Arrow keys move the choice and focus through the group, wrapping at either end. */
  function onRadioKeyDown(event: KeyboardEvent<HTMLButtonElement>, index: number) {
    const step =
      event.key === "ArrowRight" || event.key === "ArrowDown"
        ? 1
        : event.key === "ArrowLeft" || event.key === "ArrowUp"
          ? -1
          : 0;
    if (step === 0) return;
    event.preventDefault();
    choose(samples[(index + step + samples.length) % samples.length].id);
  }

  return (
    <section className="demo-page">
      <div className="demo-intro">
        <div>
          <h1 className="demo-title">Plate recognition on GTA V footage</h1>
          <p className="demo-lead">
            Completed results for two short sample clips, processed ahead of time. Select a track to
            jump to its best reading.
          </p>
        </div>
        <div className="demo-controls">
          <div role="radiogroup" aria-label="Sample clip" className="segmented">
            {samples.map((job, index) => {
              const checked = job.id === selected?.id;
              return (
                <button
                  key={job.id}
                  ref={(node) => {
                    if (node) radioRefs.current.set(job.id, node);
                    else radioRefs.current.delete(job.id);
                  }}
                  type="button"
                  role="radio"
                  aria-checked={checked}
                  tabIndex={checked ? 0 : -1}
                  onClick={() => choose(job.id)}
                  onKeyDown={(event) => onRadioKeyDown(event, index)}
                  className="segment"
                >
                  <span>{sampleLabel(job)}</span>
                  <span className="segment-sub">{`${sampleSeconds(job).toFixed(1)} s`}</span>
                </button>
              );
            })}
          </div>
          <span className="tip tip-end tip-below">
            <span className="tip-target badge badge-info" tabIndex={0} aria-describedby="pre-tip">
              <CircleCheck aria-hidden="true" className="size-3" />
              Preprocessed
            </span>
            <span role="tooltip" id="pre-tip" className="tip-content">
              These clips were processed ahead of time with the default settings. Nothing runs in
              this demo; results load instantly.
            </span>
          </span>
        </div>
      </div>
      {index.isPending && <p role="status" className="demo-note">Loading samples…</p>}
      {index.isError && (
        <p role="alert" className="demo-note">
          {`Could not load the demo samples: ${index.error.message}`}
        </p>
      )}
      {index.isSuccess && samples.length === 0 && (
        <p className="demo-note">No demo samples are available.</p>
      )}
      {detail.isError && (
        <p role="alert" className="demo-note">
          {`Could not load this sample: ${detail.error.message}`}
        </p>
      )}
      {detail.data && (
        <ResultsView key={detail.data.id} source={staticSource(detail.data, samplesBase())} />
      )}
    </section>
  );
}
