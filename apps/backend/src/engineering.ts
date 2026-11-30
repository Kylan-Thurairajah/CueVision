import type { FastifyInstance } from "fastify";
import { writeFile } from "node:fs/promises";
import type { Pool } from "pg";
import type { Job } from "./store.js";

const heartbeatIntervalMs = 5000;
const requestWindow = 100;
const diagnosticRoutes = new Set([
  "/sessions", "/jobs", "/jobs/:id", "/jobs/:id/original", "/jobs/:id/overlay",
]);

interface RequestEvent {
  at: string;
  event: "request_finished";
  route: string;
  status: number;
  durationMs: number;
}

interface RecentJob {
  id: string;
  source: string;
  status: Job["status"];
  attempts: number;
  createdAt: Date;
  startedAt: Date | null;
  completedAt: Date | null;
  queueMs: number | null;
  processingMs: number | null;
}

function rounded(duration: number) {
  return Math.round(duration * 10) / 10;
}

export function registerEngineering(app: FastifyInstance, pool: Pool) {
  const requestEvents: RequestEvent[] = [];
  app.addHook("onResponse", async (request, reply) => {
    const route = request.routeOptions.url;
    if (!route || !diagnosticRoutes.has(route)) return;
    if (requestEvents.length === requestWindow) requestEvents.shift();
    requestEvents.push({
      at: new Date().toISOString(),
      event: "request_finished",
      route: `${request.method} ${route}`,
      status: reply.statusCode,
      durationMs: rounded(reply.elapsedTime),
    });
  });

  app.get("/engineering/snapshot", async (_request, reply) => {
    try {
      const [counts, workers, jobs, sources] = await Promise.all([
        pool.query<{ status: Job["status"]; count: number }>(
          "SELECT status, count(*)::double precision AS count FROM jobs GROUP BY status",
        ),
        pool.query<{ id: string; lastSeenAt: Date; ready: boolean }>(`
          SELECT id, last_seen_at AS "lastSeenAt",
                 ready AND last_seen_at >= now() - interval '15 seconds' AS ready
          FROM worker_heartbeats
          WHERE last_seen_at >= now() - interval '1 hour'
          ORDER BY last_seen_at DESC, id
          LIMIT 20
        `),
        pool.query<RecentJob>(`
          SELECT jobs.id, sessions.source, jobs.status, jobs.attempts,
                 jobs.created_at AS "createdAt", jobs.started_at AS "startedAt",
                 jobs.completed_at AS "completedAt",
                 CASE WHEN jobs.started_at IS NOT NULL
                      THEN GREATEST(0, EXTRACT(EPOCH FROM jobs.started_at - jobs.created_at) * 1000)
                 END::double precision AS "queueMs",
                 CASE WHEN jobs.attempt_started_at IS NOT NULL AND jobs.status <> 'queued'
                      THEN GREATEST(0, EXTRACT(EPOCH FROM COALESCE(jobs.completed_at, now()) - jobs.attempt_started_at) * 1000)
                 END::double precision AS "processingMs"
          FROM jobs
          JOIN sessions ON sessions.id = jobs.session_id
          ORDER BY jobs.created_at DESC, jobs.id DESC
          LIMIT 25
        `),
        pool.query<{ source: string; sessionCount: number; lastCaptureAt: Date | null }>(`
          SELECT sessions.source, count(DISTINCT sessions.id)::double precision AS "sessionCount",
                 max(jobs.created_at) AS "lastCaptureAt"
          FROM sessions
          LEFT JOIN jobs ON jobs.session_id = sessions.id
          GROUP BY sessions.source
          ORDER BY sessions.source
        `),
      ]);
      const queue = { queued: 0, processing: 0, completed: 0, failed: 0 };
      for (const { status, count } of counts.rows) queue[status] = count;
      const durations = requestEvents.map(({ durationMs }) => durationMs).sort((left, right) => left - right);
      const count = durations.length;
      const medianMs = count
        ? rounded((durations[Math.floor((count - 1) / 2)] + durations[Math.floor(count / 2)]) / 2)
        : null;
      return {
        generatedAt: new Date().toISOString(),
        queue,
        workers: workers.rows,
        jobs: jobs.rows,
        sources: sources.rows,
        requests: { count, medianMs, p95Ms: count ? durations[Math.ceil(count * 0.95) - 1] : null },
        events: requestEvents.slice(-20).reverse(),
      };
    } catch {
      return reply.code(503).send({
        error: { code: "engineering_unavailable", message: "Engineering metrics storage is unavailable." },
      });
    }
  });
}

export function startWorkerHeartbeat(
  pool: Pool, id: string, isReady: () => boolean, onError: () => void,
  readyFile?: string,
) {
  const write = async (ready: boolean) => {
    let published = false;
    try {
      await pool.query(`
        INSERT INTO worker_heartbeats (id, last_seen_at, ready)
        VALUES ($1, now(), $2)
        ON CONFLICT (id) DO UPDATE SET last_seen_at = EXCLUDED.last_seen_at, ready = EXCLUDED.ready
      `, [id, ready]);
      published = ready;
    } catch {
      onError();
    }
    if (readyFile) {
      await writeFile(readyFile, published ? "ready" : "unavailable", { mode: 0o600 }).catch(onError);
    }
  };

  let pending: Promise<void> | undefined;
  const tick = () => {
    if (pending) return;
    pending = write(isReady()).finally(() => { pending = undefined; });
  };
  // Keep heartbeat maintenance out of the Redis read and analysis loops.
  const interval = setInterval(tick, heartbeatIntervalMs);
  interval.unref();
  tick();
  return async () => {
    clearInterval(interval);
    await pending;
    await write(false);
  };
}
