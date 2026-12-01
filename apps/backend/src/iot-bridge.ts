import { readFile } from "node:fs/promises";
import { connect } from "mqtt";
import { z } from "zod";
import { parseCaptureEvent, submitSample } from "./iot-capture.js";

const settings = z.object({
  CUEVISION_IOT_ENDPOINT: z.string().regex(/^[a-z0-9](?:[a-z0-9.-]*[a-z0-9])$/i),
  CUEVISION_IOT_CLIENT_ID: z.string().regex(/^[a-zA-Z0-9_-]{1,128}$/),
  CUEVISION_IOT_TOPIC: z.string().regex(/^[a-zA-Z0-9_-]+(?:\/[a-zA-Z0-9_-]+)*$/).max(256),
  CUEVISION_IOT_CA_FILE: z.string().min(1),
  CUEVISION_IOT_CERT_FILE: z.string().min(1),
  CUEVISION_IOT_KEY_FILE: z.string().min(1),
  CUEVISION_IOT_SESSION_TOKEN: z.string().regex(/^[\w-]{43}$/),
  CUEVISION_IOT_API_URL: z.url().prefault("http://127.0.0.1:8081").transform(value => new URL(value)).refine(url =>
    url.protocol === "http:" && ["127.0.0.1", "[::1]", "localhost"].includes(url.hostname)
    && !url.username && !url.password && url.pathname === "/" && !url.search && !url.hash
  ),
});

function log(event: string, details: Record<string, unknown> = {}) {
  console.log(JSON.stringify({ event, ...details }));
}

async function main() {
  const config = settings.parse(process.env);
  const [ca, cert, key] = await Promise.all([
    readFile(config.CUEVISION_IOT_CA_FILE),
    readFile(config.CUEVISION_IOT_CERT_FILE),
    readFile(config.CUEVISION_IOT_KEY_FILE),
  ]);
  const topic = config.CUEVISION_IOT_TOPIC;
  const endpoint = config.CUEVISION_IOT_ENDPOINT;
  const transport = {
    protocol: "mqtts", host: endpoint, port: 8883, servername: endpoint,
    ca, cert, key, rejectUnauthorized: true, minVersion: "TLSv1.2",
  } as const;
  const client = connect({
    ...transport, clientId: config.CUEVISION_IOT_CLIENT_ID, clean: true,
    connectTimeout: 10000, reconnectPeriod: 3000, resubscribe: false,
  });

  client.on("error", error => {
    const code = "code" in error ? error.code : undefined;
    log("iot_connection_error", { errorType: error.name, code });
  });
  client.on("connect", () => {
    client.subscribe(topic, { qos: 1 }, (error, grants) => {
      if (error || grants?.[0]?.qos !== 1) {
        log("iot_subscription_failed");
        process.exitCode = 1;
        client.end(true);
        return;
      }
      log("iot_subscribed", { topic });
    });
  });

  let inFlight: Promise<void> | undefined;
  client.handleMessage = (packet, done) => {
    const event = packet.topic === topic && !packet.retain && Buffer.isBuffer(packet.payload)
      ? parseCaptureEvent(packet.payload) : undefined;
    if (!event) {
      log("iot_capture_ignored");
      done();
      return;
    }

    inFlight = submitSample(config.CUEVISION_IOT_API_URL, config.CUEVISION_IOT_SESSION_TOKEN, event.eventId)
      .then(job => log(job.created ? "iot_job_queued" : "iot_job_replayed", {
        eventId: event.eventId, jobId: job.jobId,
      }))
      .catch(() => log("iot_job_submission_failed", { eventId: event.eventId }))
      .finally(() => {
        inFlight = undefined;
        done();
      });
  };

  const stop = () => {
    void client.endAsync(true).then(() => inFlight);
  };
  process.once("SIGINT", stop);
  process.once("SIGTERM", stop);
  client.once("end", () => {
    process.removeListener("SIGINT", stop);
    process.removeListener("SIGTERM", stop);
  });
}

main().catch((error: unknown) => {
  if (error instanceof z.ZodError) {
    log("iot_startup_failed", { invalidSettings: error.issues.map(issue => issue.path.join(".")) });
  } else {
    log("iot_startup_failed", { errorType: error instanceof Error ? error.name : "UnknownError" });
  }
  process.exitCode = 1;
});
