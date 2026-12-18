import { describe, expect, it } from "vitest";

import { jobRefetchInterval, jobsRefetchInterval } from "@/api/hooks";
import type { Job } from "@/api/types";

const job = (status: Job["status"]) => ({ status }) as Job;

describe("jobsRefetchInterval", () => {
  it("polls the list every 2 seconds while any job is queued or running", () => {
    expect(jobsRefetchInterval([job("done"), job("running")])).toBe(2000);
    expect(jobsRefetchInterval([job("queued")])).toBe(2000);
  });

  it("stops polling when every job is terminal or the list is not loaded", () => {
    expect(jobsRefetchInterval([job("done"), job("cancelled")])).toBe(false);
    expect(jobsRefetchInterval(undefined)).toBe(false);
  });
});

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
