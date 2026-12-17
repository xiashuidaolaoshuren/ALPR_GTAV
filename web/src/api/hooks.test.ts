import { describe, expect, it } from "vitest";

import { jobRefetchInterval } from "@/api/hooks";
import type { Job } from "@/api/types";

const job = (status: Job["status"]) => ({ status }) as Job;

describe("jobRefetchInterval", () => {
  it("polls every 2 seconds while a job is queued or running", () => {
    expect(jobRefetchInterval(job("queued"))).toBe(2000);
    expect(jobRefetchInterval(job("running"))).toBe(2000);
  });

  it("stops polling once a job reaches a terminal status", () => {
    expect(jobRefetchInterval(job("done"))).toBe(false);
    expect(jobRefetchInterval(job("failed"))).toBe(false);
    expect(jobRefetchInterval(job("cancelled"))).toBe(false);
  });
});
