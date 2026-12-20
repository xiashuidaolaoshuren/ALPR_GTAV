/** Mirrors the server: `MAX_UPLOAD_BYTES` in server/routes/jobs.py. */
export const MAX_UPLOAD_BYTES = 500_000_000;

/** Mirrors the server: `ALLOWED_SUFFIXES` in server/jobs/store.py. */
const ALLOWED_EXTENSIONS = [".mp4", ".avi", ".mov", ".mkv"];

export type FileCheck = { ok: true } | { ok: false; kind: "type" | "size" };

/** Check a candidate upload before it is sent, so the server's rules are shown early. */
export function checkVideoFile(file: { name: string; size: number }): FileCheck {
  const dot = file.name.lastIndexOf(".");
  const extension = dot === -1 ? "" : file.name.slice(dot).toLowerCase();
  if (!ALLOWED_EXTENSIONS.includes(extension)) {
    return { ok: false, kind: "type" };
  }
  if (file.size > MAX_UPLOAD_BYTES) {
    return { ok: false, kind: "size" };
  }
  return { ok: true };
}
