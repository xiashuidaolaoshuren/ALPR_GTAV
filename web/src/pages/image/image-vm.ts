import type { ImageResult } from "@/api/types";

export type ConfidenceTier = "high" | "mid" | "low";

/** One plate row as the Image page renders it. */
export interface ImagePlateRow {
  /** Index plus text, so duplicate plate text stays distinct. */
  key: string;
  plate: string;
  confidence: number;
  confidencePct: string;
  tier: ConfidenceTier;
  /** True below 70%, where the page shows a "Low" label. */
  low: boolean;
}

/** View-model for the Image page. Components bind to this, never to the raw response. */
export interface ImageVm {
  annotatedSrc: string;
  count: number;
  rows: ImagePlateRow[];
}

function tierOf(confidence: number): ConfidenceTier {
  if (confidence >= 0.9) return "high";
  if (confidence >= 0.75) return "mid";
  return "low";
}

/** Map a recognition response to the Image view-model, keeping detection order. */
export function toImageVm(result: ImageResult): ImageVm {
  const rows = result.plates.map((plate, index) => ({
    key: `${index}-${plate.text}`,
    plate: plate.text,
    confidence: plate.confidence,
    confidencePct: (plate.confidence * 100).toFixed(1),
    tier: tierOf(plate.confidence),
    low: plate.confidence < 0.7,
  }));
  return {
    annotatedSrc: `data:image/png;base64,${result.annotated_png}`,
    count: rows.length,
    rows,
  };
}
