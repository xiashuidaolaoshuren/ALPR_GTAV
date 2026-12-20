/** Mirrors the server: `MAX_IMAGE_BYTES` in server/routes/images.py. */
export const MAX_IMAGE_BYTES = 20_000_000;

/** Mirrors the server: `ALLOWED_FORMATS` in server/routes/images.py (PNG, JPEG, WEBP). */
const ALLOWED_EXTENSIONS = [".png", ".jpg", ".jpeg", ".webp"];

export type ImageCheck = { ok: true } | { ok: false; kind: "type" | "size" };

/** Check a candidate image before it is sent, so the server's rules are shown early. */
export function checkImageFile(file: { name: string; size: number }): ImageCheck {
  const dot = file.name.lastIndexOf(".");
  const extension = dot === -1 ? "" : file.name.slice(dot).toLowerCase();
  if (!ALLOWED_EXTENSIONS.includes(extension)) {
    return { ok: false, kind: "type" };
  }
  if (file.size > MAX_IMAGE_BYTES) {
    return { ok: false, kind: "size" };
  }
  return { ok: true };
}
