import { Navigate, type RouteObject } from "react-router";

import { DemoLayout } from "@/components/layout/demo-layout";
import { LiveLayout } from "@/components/layout/live-layout";
import { DemoPage } from "@/pages/demo-page";
import { HistoryPage } from "@/pages/history-page";
import { ImagePage } from "@/pages/image-page";
import { JobPage } from "@/pages/job-page";
import { NewJobPage } from "@/pages/new-job-page";
import { NotFoundPage } from "@/pages/not-found-page";

export type AppMode = "live" | "demo";

/** Route table for the build mode (`VITE_MODE`). */
export function buildRoutes(mode: AppMode): RouteObject[] {
  if (mode === "demo") {
    return [
      {
        element: <DemoLayout />,
        children: [
          { index: true, element: <DemoPage /> },
          { path: "*", element: <Navigate to="/" replace /> },
        ],
      },
    ];
  }
  return [
    {
      element: <LiveLayout />,
      children: [
        { index: true, element: <NewJobPage /> },
        { path: "jobs/:id", element: <JobPage /> },
        { path: "history", element: <HistoryPage /> },
        { path: "image", element: <ImagePage /> },
        { path: "*", element: <NotFoundPage /> },
      ],
    },
  ];
}
