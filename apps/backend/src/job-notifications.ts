import { setTimeout as wait } from "node:timers/promises";
import type { Pool, PoolClient } from "pg";

export const submissionChannel = "cuevision_job_submitted";
export const relayIntervalMs = 500;

export function relayWakeup(signal: AbortSignal) {
  let notified = false;
  let sleeper: AbortController | undefined;
  return {
    notify() {
      notified = true;
      sleeper?.abort();
    },
    async wait(timeoutMs: number) {
      if (!notified && !signal.aborted) {
        sleeper = new AbortController();
        const sleepSignal = AbortSignal.any([signal, sleeper.signal]);
        try {
          await wait(timeoutMs, undefined, { signal: sleepSignal });
        } catch (error) {
          if (!sleepSignal.aborted) throw error;
        } finally {
          sleeper = undefined;
        }
      }
      notified = false;
    },
  };
}

async function listen(client: PoolClient, signal: AbortSignal, notify: () => void) {
  let finish: () => void = () => {};
  const disconnected = new Promise<void>(resolve => { finish = resolve; });
  client.on("notification", notify);
  client.on("error", finish);
  client.on("end", finish);
  signal.addEventListener("abort", finish, { once: true });
  try {
    if (signal.aborted) return;
    await Promise.race([client.query(`LISTEN ${submissionChannel}`), disconnected]);
    if (!signal.aborted) notify();
    await disconnected;
  } finally {
    signal.removeEventListener("abort", finish);
    client.off("notification", notify);
    client.off("error", finish);
    client.off("end", finish);
  }
}

export async function watchJobSubmissions(
  pool: Pool, signal: AbortSignal, notify: () => void, unavailable: () => void,
) {
  while (!signal.aborted) {
    try {
      const client = await pool.connect();
      try {
        await listen(client, signal, notify);
      } finally {
        // End the session to release its LISTEN registration.
        client.release(true);
      }
    } catch {
      // Durable polling continues if the listener cannot connect.
    }
    if (signal.aborted) return;
    unavailable();
    await wait(1000, undefined, { signal }).catch(() => undefined);
  }
}
