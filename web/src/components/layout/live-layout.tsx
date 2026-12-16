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
    <div className="grid min-h-screen grid-cols-1 md:grid-cols-[var(--sidebar-w)_minmax(0,1fr)]">
      <aside
        aria-label="Primary"
        className="flex flex-col gap-4 border-b border-border bg-sidebar p-4 md:border-r md:border-b-0"
      >
        <div className="flex items-center gap-3">
          <Brand className="text-foreground" />
          <div className="flex flex-col leading-tight">
            <span className="font-semibold">ALPR</span>
            <span className="text-xs text-muted-foreground">Local plate recognition</span>
          </div>
        </div>
        <nav aria-label="Main">
          <ul className="flex flex-wrap gap-1">
            {NAV.map(({ to, label, icon: Icon, end }) => (
              <li key={to}>
                <NavLink
                  to={to}
                  end={end}
                  className={({ isActive }) =>
                    cn(
                      "flex items-center gap-2 rounded-md px-3 py-2 text-sm hover:bg-accent",
                      isActive && "bg-accent font-medium",
                    )
                  }
                >
                  <Icon aria-hidden="true" className="size-4" />
                  <span>{label}</span>
                </NavLink>
              </li>
            ))}
          </ul>
        </nav>
      </aside>
      <div className="flex min-w-0 flex-col">
        <header className="flex h-[var(--topbar-h)] items-center justify-between gap-2 border-b border-border px-4">
          <nav aria-label="Breadcrumb" className="min-w-0 truncate text-sm text-muted-foreground">
            {sectionTitle(pathname)}
          </nav>
          <div className="flex items-center gap-2">
            <ThemeToggle />
          </div>
        </header>
        <main id="view" tabIndex={-1} className="min-w-0 flex-1 p-6">
          <Outlet />
        </main>
      </div>
    </div>
  );
}
