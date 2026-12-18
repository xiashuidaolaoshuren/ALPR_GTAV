import { Trash2 } from "lucide-react";
import { useState } from "react";
import { Link } from "react-router";

import { useDeleteJob, useJobs } from "@/api/hooks";
import { Button } from "@/components/ui/button";
import { toHistoryRow, type HistoryRow } from "@/pages/history/history-vm";
import "@/pages/history/history.css";

/** History: every job on this machine, newest first, with status, Open and delete. */
export function HistoryPage() {
  const jobs = useJobs();
  const del = useDeleteJob();
  const [pending, setPending] = useState<HistoryRow | null>(null);
  const rows = (jobs.data ?? []).map(toHistoryRow);

  return (
    <section className="hx-page">
      <div className="hx-head">
        <div>
          <h1 className="hx-title">History</h1>
          <p className="hx-lead">
            All jobs on this machine, newest first. Results and exports stay until you delete a job.
          </p>
        </div>
      </div>

      {jobs.isPending && (
        <p role="status" className="text-sm text-muted-foreground">
          Loading jobs…
        </p>
      )}
      {jobs.isError && (
        <p role="alert" className="text-sm text-destructive">
          {jobs.error.message}
        </p>
      )}
      {del.isError && (
        <p role="alert" className="text-sm text-destructive">
          {del.error.message}
        </p>
      )}

      {pending && (
        <div role="alertdialog" aria-modal="true" aria-label="Delete this job?" className="hx-card p-5">
          <p className="text-sm">
            <strong>{pending.fileName}</strong>
            {pending.statusKind === "done" || pending.statusKind === "warning"
              ? " and its outputs (results, annotated video, summary and per-frame exports) will be removed from this machine."
              : " and its log will be removed from the history."}{" "}
            The source video isn&apos;t affected. This can&apos;t be undone.
          </p>
          <div className="mt-4 flex justify-end gap-2">
            <Button variant="outline" onClick={() => setPending(null)}>
              Cancel
            </Button>
            <Button
              variant="destructive"
              onClick={() => del.mutate(pending.id, { onSettled: () => setPending(null) })}
            >
              Delete job
            </Button>
          </div>
        </div>
      )}

      {jobs.isSuccess && rows.length === 0 && (
        <div className="hx-card">
          <div className="hx-empty">
            <p className="font-medium">No jobs yet</p>
            <p className="text-sm text-muted-foreground">Jobs you start appear here, newest first.</p>
            <Link to="/" className="rounded-md border px-3 py-1.5 text-sm">
              New job
            </Link>
          </div>
        </div>
      )}

      {rows.length > 0 && (
        <div className="hx-card">
          <div className="hx-scroll">
            <table className="hx-table">
              <caption className="sr-only">Job history, newest first</caption>
              <thead>
                <tr>
                  <th scope="col">Source file</th>
                  <th scope="col">Submitted</th>
                  <th scope="col">Status</th>
                  <th scope="col" className="hx-right">
                    Actions
                  </th>
                </tr>
              </thead>
              <tbody>
                {rows.map((row) => (
                  <tr key={row.id}>
                    <td>
                      <div className="hx-file">
                        <span className="hx-file-name" title={row.fileName}>
                          {row.fileName}
                        </span>
                        <span className="hx-file-id">{row.id}</span>
                      </div>
                    </td>
                    <td className="hx-mono">{row.submitted}</td>
                    <td>
                      <div className="hx-status">
                        <span>{row.statusLabel}</span>
                        {row.detail !== null && <span className="hx-detail">{row.detail}</span>}
                      </div>
                    </td>
                    <td>
                      <div className="hx-actions">
                        <Link
                          to={`/jobs/${row.id}`}
                          aria-label={`Open ${row.fileName}`}
                          className="rounded-md border px-3 py-1 text-sm"
                        >
                          Open
                        </Link>
                        <Button
                          variant="ghost"
                          size="icon-sm"
                          disabled={!row.canDelete}
                          onClick={() => setPending(row)}
                          aria-label={`Delete ${row.fileName}`}
                          title={row.deleteBlockedReason ?? "Delete job"}
                        >
                          <Trash2 />
                        </Button>
                        {row.deleteBlockedReason && (
                          <span className="hx-reason">{row.deleteBlockedReason}</span>
                        )}
                      </div>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </section>
  );
}
