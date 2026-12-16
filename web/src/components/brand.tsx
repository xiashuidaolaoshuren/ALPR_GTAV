/** ALPR mark from the prototype: a plate inside a camera frame. */
export function Brand({ className }: { className?: string }) {
  return (
    <svg
      className={className}
      width="32"
      height="32"
      viewBox="0 0 32 32"
      aria-hidden="true"
      focusable="false"
    >
      <rect x="0.5" y="0.5" width="31" height="31" rx="7" fill="currentColor" opacity=".08" stroke="currentColor" strokeOpacity=".2" />
      <rect x="6" y="11" width="20" height="10" rx="2" fill="none" stroke="currentColor" strokeWidth={1.8} />
      <path d="M9.5 16h2.5M14 16h3.5M19.5 16h3" stroke="currentColor" strokeWidth={1.8} strokeLinecap="round" />
      <path
        d="M4 8V6a2 2 0 0 1 2-2h2M24 4h2a2 2 0 0 1 2 2v2M28 24v2a2 2 0 0 1-2 2h-2M8 28H6a2 2 0 0 1-2-2v-2"
        fill="none"
        stroke="currentColor"
        strokeWidth={1.6}
        strokeLinecap="round"
      />
    </svg>
  );
}
