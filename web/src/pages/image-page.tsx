import {
  AlertCircle,
  AlertTriangle,
  Clock,
  ImageIcon,
  Loader2,
  RotateCcw,
  ScanLine,
  X,
} from "lucide-react";
import { useEffect, useRef, useState } from "react";

import { ApiError } from "@/api/client";
import { useDetectImage } from "@/api/hooks";
import { Button } from "@/components/ui/button";
import { checkImageFile, MAX_IMAGE_BYTES } from "@/pages/image/check-image";
import { toImageVm } from "@/pages/image/image-vm";
import "@/pages/image/image.css";
import { formatFileSize } from "@/pages/new-job/format-size";

const UPLOAD_ERRORS = {
  type: {
    title: "Unsupported file type",
    text: (name: string) => `${name} isn't an image. Choose a PNG, JPEG or WebP file.`,
  },
  size: {
    title: "Image too large",
    text: (name: string) => `${name} is over the ${MAX_IMAGE_BYTES / 1_000_000} MB limit.`,
  },
} as const;

type UploadError = { kind: keyof typeof UPLOAD_ERRORS; name: string };

/** Image page: choose or drop one screenshot, then recognize the plates in it. */
export function ImagePage() {
  const [file, setFile] = useState<File | null>(null);
  const [preview, setPreview] = useState<{ file: File; url: string } | null>(null);
  const [size, setSize] = useState<{ file: File; width: number; height: number } | null>(null);
  const [uploadError, setUploadError] = useState<UploadError | null>(null);
  const [dragging, setDragging] = useState(false);
  const inputRef = useRef<HTMLInputElement>(null);
  const detect = useDetectImage();
  const vm = detect.data ? toImageVm(detect.data) : null;
  const busy = detect.error instanceof ApiError && detect.error.code === "inference_busy";

  // The URL belongs to one file; a render for another file must never use it, since the
  // cleanup revokes it as soon as the file changes.
  const previewUrl = preview && preview.file === file ? preview.url : null;

  useEffect(() => {
    if (!file) return;
    const url = URL.createObjectURL(file);
    setPreview({ file, url });
    return () => URL.revokeObjectURL(url);
  }, [file]);

  function chooseFile(candidate: File | undefined) {
    if (!candidate) return;
    detect.reset();
    const result = checkImageFile(candidate);
    if (result.ok) {
      setFile(candidate);
      setUploadError(null);
    } else {
      setFile(null);
      setUploadError({ kind: result.kind, name: candidate.name });
    }
  }

  function removeFile() {
    detect.reset();
    setFile(null);
    setUploadError(null);
    if (inputRef.current) inputRef.current.value = "";
  }

  return (
    <section className="im-page">
      <div className="im-head">
        <div>
          <h1 className="im-title">Image</h1>
          <p className="im-lead">
            Recognize plates in a single screenshot. Uses the same models as video jobs.
          </p>
        </div>
      </div>

      <div className="im-grid">
        <section className="im-card" aria-labelledby="img-title">
          <div className="im-card-header">
            <div className="im-card-titles">
              <h2 id="img-title" className="im-card-title">
                Image
              </h2>
              <p className="im-card-desc">PNG, JPEG or WebP</p>
            </div>
          </div>
          <div className="im-card-content">
            <input
              ref={inputRef}
              type="file"
              accept="image/png,image/jpeg,image/webp"
              aria-label="Choose image file"
              className="sr-only"
              onChange={(event) => chooseFile(event.target.files?.[0])}
            />
            {!file && (
              <div
                role="group"
                aria-label="Source image"
                className="im-dropzone"
                data-over={dragging || undefined}
                onDragOver={(event) => {
                  event.preventDefault();
                  setDragging(true);
                }}
                onDragLeave={() => setDragging(false)}
                onDrop={(event) => {
                  event.preventDefault();
                  setDragging(false);
                  chooseFile(event.dataTransfer.files[0]);
                }}
              >
                <span className="im-dz-icon">
                  <ImageIcon aria-hidden="true" className="size-5" />
                </span>
                <p className="im-dz-title">Drag a screenshot here</p>
                <p className="im-dz-sub">PNG, JPEG or WebP · one image at a time</p>
                <div className="im-dz-row">
                  <Button variant="outline" size="sm" onClick={() => inputRef.current?.click()}>
                    Browse files
                  </Button>
                </div>
              </div>
            )}

            {file && (
              <div className="im-file-card">
                <div className="im-file-icon">
                  <ImageIcon aria-hidden="true" className="size-5" />
                </div>
                <div className="im-file-text">
                  <span className="im-file-name" title={file.name}>
                    {file.name}
                  </span>
                  <span className="im-file-meta">
                    {formatFileSize(file.size)}
                    {size && size.file === file && ` · ${size.width}×${size.height}`}
                  </span>
                </div>
                <Button variant="outline" size="sm" onClick={() => inputRef.current?.click()}>
                  Replace
                </Button>
                <Button
                  variant="ghost"
                  size="icon-sm"
                  aria-label="Remove image"
                  onClick={removeFile}
                >
                  <X aria-hidden="true" />
                </Button>
              </div>
            )}

            {uploadError && (
              <div role="alert" className="im-alert im-alert--danger">
                <AlertCircle aria-hidden="true" className="im-alert-icon" />
                <div className="im-alert-body">
                  <p className="im-alert-title">{UPLOAD_ERRORS[uploadError.kind].title}</p>
                  <div className="im-alert-text">
                    {UPLOAD_ERRORS[uploadError.kind].text(uploadError.name)}
                  </div>
                </div>
              </div>
            )}

            {busy && (
              <div role="alert" className="im-alert im-alert--warn">
                <AlertTriangle aria-hidden="true" className="im-alert-icon" />
                <div className="im-alert-body">
                  <p className="im-alert-title">Models busy, a video job is running</p>
                  <div className="im-alert-text">
                    Image analysis is unavailable while a video job runs. Image requests don&apos;t
                    wait or queue behind videos, so this one was refused. Your image is still
                    selected; retry once the video job finishes.
                  </div>
                </div>
                <div className="im-alert-actions">
                  <Button
                    size="sm"
                    onClick={() => {
                      if (file) detect.mutate(file);
                    }}
                  >
                    <RotateCcw aria-hidden="true" />
                    Retry
                  </Button>
                </div>
              </div>
            )}

            {detect.isError && !busy && (
              <div role="alert" className="im-alert im-alert--danger">
                <AlertCircle aria-hidden="true" className="im-alert-icon" />
                <div className="im-alert-body">
                  <p className="im-alert-title">Couldn&apos;t recognize plates</p>
                  <div className="im-alert-text">{detect.error.message}</div>
                </div>
              </div>
            )}

            {file && previewUrl && (
              <div className="im-frame">
                <img
                  src={vm ? vm.annotatedSrc : previewUrl}
                  alt={vm ? "Annotated screenshot" : "Selected screenshot"}
                  onLoad={(event) => {
                    const { naturalWidth, naturalHeight } = event.currentTarget;
                    if (file) setSize({ file, width: naturalWidth, height: naturalHeight });
                  }}
                />
                <span className="im-tag">{vm ? "Annotated" : "Preview"}</span>
                {detect.isPending && (
                  <div className="im-loading">
                    <Loader2 aria-hidden="true" className="size-[22px] animate-spin" />
                    <span>Recognizing plates…</span>
                  </div>
                )}
              </div>
            )}

            {file && !busy && (
              <div className="im-row">
                <Button
                  variant={vm ? "outline" : "default"}
                  disabled={detect.isPending}
                  onClick={() => {
                    if (file) detect.mutate(file);
                  }}
                >
                  {detect.isPending ? (
                    <Loader2 aria-hidden="true" className="animate-spin" />
                  ) : vm ? (
                    <RotateCcw aria-hidden="true" />
                  ) : (
                    <ScanLine aria-hidden="true" />
                  )}
                  {detect.isPending ? "Recognizing…" : vm ? "Run again" : "Recognize plates"}
                </Button>
                {!vm && !detect.isPending && (
                  <span className="im-helper">Uses the current default settings.</span>
                )}
              </div>
            )}
          </div>
        </section>

        <section className="im-card" aria-labelledby="ip-title" aria-busy={detect.isPending}>
          <div className="im-card-header im-card-header--plates">
            <div className="im-card-titles">
              <h2 id="ip-title" className="im-card-title">
                Recognized plates
                {vm && vm.count > 0 && <span className="im-badge">{vm.count}</span>}
              </h2>
              <p className="im-card-desc">Plate text and confidence per detection</p>
            </div>
          </div>
          {detect.isPending && (
            <div className="im-skeleton-list">
              <span className="im-skeleton" style={{ width: "70%" }} />
              <span className="im-skeleton" style={{ width: "55%" }} />
              <span className="im-skeleton" style={{ width: "62%" }} />
            </div>
          )}
          {!vm && !busy && !detect.isPending && (
            <div className="im-empty">
              <span className="im-empty-icon">
                <ScanLine aria-hidden="true" className="size-5" />
              </span>
              <p className="im-empty-title">No results yet</p>
              <p className="im-empty-text">
                {file
                  ? "Select Recognize plates to read the plates in this image."
                  : "Choose a screenshot to see recognized plates here."}
              </p>
            </div>
          )}
          {busy && (
            <div className="im-empty">
              <span className="im-empty-icon">
                <Clock aria-hidden="true" className="size-5" />
              </span>
              <p className="im-empty-title">Not analyzed: models busy</p>
              <p className="im-empty-text">
                Image analysis is unavailable until the video job finishes. Your image is kept, so
                you can retry.
              </p>
            </div>
          )}
          {vm && vm.count === 0 && (
            <div className="im-empty">
              <span className="im-empty-icon">
                <ScanLine aria-hidden="true" className="size-5" />
              </span>
              <p className="im-empty-title">No plates recognized</p>
              <p className="im-empty-text">
                No plate in this image passed the detection and OCR thresholds. Try a closer or
                sharper screenshot.
              </p>
            </div>
          )}
          {vm && vm.count > 0 && (
            <div className="im-table-wrap">
              <table className="im-table">
                <caption className="sr-only">Recognized plates in this image</caption>
                <thead>
                  <tr>
                    <th scope="col">Plate</th>
                    <th scope="col">Confidence</th>
                  </tr>
                </thead>
                <tbody>
                  {vm.rows.map((row) => (
                    <tr key={row.key}>
                      <td>
                        <span className="im-plate">{row.plate}</span>
                      </td>
                      <td>
                        <div className="im-conf" data-tier={row.tier}>
                          <span className="im-conf-val">{`${row.confidencePct}%`}</span>
                          <span className="im-conf-bar" aria-hidden="true">
                            <span style={{ ["--v" as string]: row.confidence }} />
                          </span>
                          {row.low && <span className="im-conf-low">Low</span>}
                        </div>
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
