import type { Job } from "@/api/types";

export interface JobStats {
  tracks: string;
  frames: string;
  length: string;
}

function clock(totalSeconds: number): string {
  const whole = Math.floor(totalSeconds);
  const minutes = String(Math.floor(whole / 60)).padStart(2, "0");
  const seconds = String(whole % 60).padStart(2, "0");
  return `${minutes}:${seconds}`;
}

/** The three stat cards shown for a finished job: tracks, frames and video length. */
export function toJobStats(job: Job): JobStats {
  const info = job.video_info;
  return {
    tracks: job.summary ? String(job.summary.length) : "—",
    frames: info ? info.total_frames.toLocaleString("en-US") : "—",
    length: info && info.fps > 0 ? clock(info.total_frames / info.fps) : "—",
  };
}
