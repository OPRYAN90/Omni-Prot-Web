/**
 * Polling utilities for async job results
 */

import type { PredictionResult } from "./types";

const POLL_INTERVAL_MS = 1000; // 1 second
const MAX_POLL_ATTEMPTS = 1800; // 30 minutes max

export interface PollOptions {
  onPending?: () => void;
  signal?: AbortSignal;
}

/**
 * Poll for job results until complete or failed.
 *
 * @param callId - The job ID returned from /submit
 * @param options - Optional callbacks and abort signal
 * @returns The prediction result
 * @throws Error if job fails or times out
 */
export async function pollResult(
  callId: string,
  options: PollOptions = {}
): Promise<PredictionResult> {
  const { onPending, signal } = options;

  let attempts = 0;

  while (attempts < MAX_POLL_ATTEMPTS) {
    // Check for abort
    if (signal?.aborted) {
      throw new Error("Request cancelled");
    }

    const response = await fetch(`/api/result/${callId}`, {
      method: "GET",
      signal,
    });

    if (response.status === 202) {
      // Job still pending
      onPending?.();
      await sleep(POLL_INTERVAL_MS);
      attempts++;
      continue;
    }

    const data = await response.json();

    if (!response.ok) {
      // Job failed or not found
      throw new Error(data?.error ?? `Request failed with status ${response.status}`);
    }

    // Success - return result
    return data as PredictionResult;
  }

  throw new Error("Job timed out after 30 minutes");
}

function sleep(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms));
}
