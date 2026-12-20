import { History, Image as ImageIcon, Plus } from "lucide-react";
import { NavLink, Outlet, useLocation } from "react-router";

import { Brand } from "@/components/brand";
import { ThemeToggle } from "@/components/theme-toggle";
import { cn } from "@/lib/utils";

const NAV = [
  { to: "/", label: "New job", icon: Plus, end: true },
  { to: "/history", label: "History", icon: History, end: false },
  { to: "/image", label: "Image", icon: ImageIcon, end: false },
];

/** Section name for the breadcrumb, derived from the current path. */
export function sectionTitle(pathname: string): string {
  if (pathname === "/") return "New job";
  if (pathname.startsWith("/jobs/")) return "Job";
  if (pathname.startsWith("/history")) return "History";
  if (pathname.startsWith("/image")) return "Image";
  return "Not found";
}

/** Shell for the live app: navigation sidebar, top bar and page outlet. */
export function LiveLayout() {
  const { pathname } = useLocation();
  return (
    <div className="grid min-h-screen grid-cols-1 max-[899px]:grid-rows-[auto_minmax(0,1fr)] min-[900px]:grid-cols-[var(--sidebar-w)_minmax(0,1fr)]">
      <aside
        aria-label="Primary"
        className="flex flex-col gap-4 border-b border-border bg-sidebar p-4 max-[899px]:flex-row max-[899px]:flex-wrap max-[899px]:items-center max-[899px]:gap-2 max-[899px]:px-3 max-[899px]:py-2 min-[900px]:sticky min-[900px]:top-0 min-[900px]:h-screen min-[900px]:border-r min-[900px]:border-b-0 min-[900px]:px-3"
      >
        <div className="flex items-center gap-3 px-2 pt-1 pb-2 max-[899px]:p-0">
          <Brand className="text-foreground" />
          <div className="flex flex-col leading-tight">
            <span className="font-semibold">ALPR</span>
            <span className="text-xs text-muted-foreground max-[899px]:hidden">
              Local plate recognition
            </span>
          </div>
        </div>
        <nav aria-label="Main" className="max-[899px]:flex-1">
          <ul className="grid gap-0.5 max-[899px]:flex max-[899px]:flex-wrap max-[899px]:gap-1">
            {NAV.map(({ to, label, icon: Icon, end }) => (
              <li key={to}>
                <NavLink
                  to={to}
                  end={end}
                  className={({ isActive }) =>
                    cn(
                      "flex h-9 items-center gap-2.5 rounded-md px-2.5 text-sm font-medium hover:bg-accent",
                      isActive && "bg-accent",
                    )
                  }
                >
                  <Icon aria-hidden="true" className="size-4 text-muted-foreground" />
                  <span>{label}</span>
                </NavLink>
              </li>
            ))}
          </ul>
        </nav>
      </aside>
      <div className="flex min-w-0 flex-col">
        <header className="sticky top-0 z-30 flex min-h-[var(--topbar-h)] items-center justify-between gap-2 border-b border-border bg-background/90 px-6 py-2 backdrop-blur max-[899px]:px-4">
          <nav aria-label="Breadcrumb" className="min-w-0 truncate text-sm text-muted-foreground">
            {sectionTitle(pathname)}
          </nav>
          <div className="flex items-center gap-2">
            <ThemeToggle />
          </div>
        </header>
        <main
          id="view"
          tabIndex={-1}
          className="mx-auto w-full min-w-0 max-w-[1480px] flex-1 px-8 pt-6 pb-28 max-[899px]:px-4 max-[899px]:pt-4"
        >
          <Outlet />
        </main>
      </div>
    </div>
  );
}
