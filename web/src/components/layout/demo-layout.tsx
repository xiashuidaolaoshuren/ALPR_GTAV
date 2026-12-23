import { Outlet } from "react-router";

import { Brand } from "@/components/brand";
import { ThemeToggle } from "@/components/theme-toggle";

/** Shell for the static demo build: no sidebar, no processing controls. */
export function DemoLayout() {
  return (
    <div className="flex min-h-screen flex-col">
      <header className="flex h-[var(--topbar-h)] items-center justify-between gap-2 border-b border-border px-4">
        <div className="flex items-center gap-3">
          <Brand className="text-foreground" />
          <div className="flex flex-col leading-tight">
            <span className="font-semibold">ALPR</span>
            <span className="text-xs text-muted-foreground">Demo · sample results</span>
          </div>
        </div>
        <ThemeToggle />
      </header>
      <main
        id="view"
        tabIndex={-1}
        className="mx-auto w-full min-w-0 max-w-[1480px] flex-1 px-8 py-6 max-[899px]:px-4 max-[899px]:pt-4"
      >
        <Outlet />
      </main>
    </div>
  );
}
