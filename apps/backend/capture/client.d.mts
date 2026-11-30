export type Source = "upload" | "simulated" | "replay";
export type Felt = "auto" | "green" | "blue";
export type JobStatus = "queued" | "processing" | "completed" | "failed";

export interface Capture {
  readonly source: Source;
  readonly file: File;
  readonly felt: Felt;
  readonly key: string;
}

export interface Submission {
  id: string;
  status: 200 | 202;
  sessionId: string;
}

export interface Job {
  id: string;
  status: JobStatus;
  attempts: number;
  createdAt: string;
  updatedAt: string;
  startedAt: string | null;
  attemptStartedAt: string | null;
  completedAt: string | null;
  result: {
    advice: string;
    outcome: "recommendation" | "no_usable_table" | "no_cue_ball" | "no_clear_pot";
    rectified: boolean;
    num_balls: number;
    cue_idx: number | null;
    best: { object_idx: number; pocket: [number, number]; ghost: [number, number]; score: number; cut_deg: number } | null;
    overlay_width: number;
    overlay_height: number;
  } | null;
  error: string | null;
  originalUrl: string;
  overlayUrl: string | null;
}

export class CaptureError extends Error {
  readonly retryable: boolean;
  constructor(message: string, retryable?: boolean);
}

export function createCaptureClient(options?: {
  baseUrl?: string;
  fetchImpl?: typeof fetch;
  timeoutMs?: number;
}): {
  prepare(source: Source, file: File, felt?: Felt): Capture;
  submit(capture: Capture): Promise<Submission>;
  job(capture: Pick<Capture, "source">, id: string): Promise<Job>;
  jobs(source: Source): Promise<{ jobs: Job[] }>;
  artifact(capture: Pick<Capture, "source">, path: string): Promise<Blob>;
};
