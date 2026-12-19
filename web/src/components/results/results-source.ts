import { api } from "@/api/client";
import type { Job } from "@/api/types";

/** Where a Results view reads its job and files from: the live API or a static demo folder. */
export interface ResultsSource {
  job: Job;
  urls: {
    video: string;
    summaryCsv: string;
    platesJson: string;
    platesCsv: string;
  };
}

/** Results for a sample shipped with the static demo: `<base>/<job id>/<file>`. */
export function staticSource(job: Job, base: string): ResultsSource {
  const folder = `${base.replace(/\/$/, "")}/${job.id}`;
  const output = job.video_info?.output;
  return {
    job,
    urls: {
      video: output ? `${folder}/${output}` : "",
      summaryCsv: `${folder}/summary.csv`,
      platesJson: `${folder}/plates.json`,
      platesCsv: `${folder}/plates.csv`,
    },
  };
}

/** Results for a live job, served by the ALPR server. */
export function apiSource(job: Job): ResultsSource {
  return {
    job,
    urls: {
      video: api.urls.video(job.id),
      summaryCsv: api.urls.summaryCsv(job.id),
      platesJson: api.urls.platesJson(job.id),
      platesCsv: api.urls.platesCsv(job.id),
    },
  };
}
