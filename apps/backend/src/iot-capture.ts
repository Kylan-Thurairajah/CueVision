import { z } from "zod";

const captureEvent = z.strictObject({ eventId: z.uuid().transform(value => value.toLowerCase()) });
const jobResponse = z.object({ id: z.uuid() });

export function parseCaptureEvent(payload: Buffer) {
  if (payload.length > 1024) return undefined;
  try {
    const parsed = captureEvent.safeParse(JSON.parse(payload.toString("utf8")));
    return parsed.success ? parsed.data : undefined;
  } catch (error) {
    if (!(error instanceof SyntaxError)) throw error;
    return undefined;
  }
}

export async function submitSample(api: URL, token: string, eventId: string) {
  const sample = await fetch(new URL("/capture/sample.jpg", api), {
    signal: AbortSignal.timeout(5000),
    redirect: "error",
  });
  if (!sample.ok) {
    await sample.body?.cancel();
    throw new Error(`Sample download returned HTTP ${sample.status}`);
  }

  const form = new FormData();
  form.set("image", await sample.blob(), "sample.jpg");
  const response = await fetch(new URL("/jobs", api), {
    method: "POST",
    headers: { Authorization: `Bearer ${token}`, "Idempotency-Key": eventId },
    body: form,
    signal: AbortSignal.timeout(15000),
    redirect: "error",
  });
  if (response.status !== 200 && response.status !== 202) {
    await response.body?.cancel();
    throw new Error(`Job submission returned HTTP ${response.status}`);
  }

  const { id } = jobResponse.parse(await response.json());
  return { jobId: id, created: response.status === 202 };
}
