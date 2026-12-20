/** Format a byte count as megabytes with one decimal place, e.g. "296.0 MB". */
export function formatFileSize(bytes: number): string {
  return `${(bytes / 1_000_000).toFixed(1)} MB`;
}
