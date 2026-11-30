import { useEffect, useRef, useState } from "react";
import type { MouseEvent, ReactNode } from "react";
import { createRoot } from "react-dom/client";
import { CaptureError, createCaptureClient, type Planner, type Simulation } from "../capture/client.mjs";
import "./styles.css";

const client = createCaptureClient();
type Source = Parameters<typeof client.prepare>[0];
type Capture = ReturnType<typeof client.prepare>;
type Felt = NonNullable<Parameters<typeof client.prepare>[2]>;
type Job = Awaited<ReturnType<typeof client.job>>;
type Submission = Awaited<ReturnType<typeof client.submit>>;
type JobStatus = "queued" | "processing" | "completed" | "failed";
type View = "workspace" | "engineering";
const sources: Source[] = ["simulated", "upload", "replay"];
const sourceNames = { simulated: "Simulated wearable", upload: "Local upload", replay: "Frame replay" };
const stages = { queued: "Queued", processing: "Analyzing table", completed: "Completed", failed: "Failed" };
const pocketNames: Record<string, string> = {
  TL: "top-left", TM: "top-middle", TR: "top-right", BL: "bottom-left", BM: "bottom-middle", BR: "bottom-right",
};
const canSpeak = typeof speechSynthesis !== "undefined" && typeof SpeechSynthesisUtterance !== "undefined";

interface Frame {
  capture: Capture;
  name: string;
  submission?: Submission;
  job?: Job;
  overlay?: Blob;
}

interface Batch {
  source: Source;
  felt: Felt;
  planner: Planner;
  load: () => File[] | Promise<File[]>;
  frames: Frame[];
  index: number;
  running: boolean;
}

interface HistoryEntry {
  source: Source;
  job: Job;
}

interface Result {
  name: string;
  source: Source;
  original: Blob;
  job?: Job;
  overlay?: Blob;
}

interface Snapshot {
  generatedAt: string;
  queue: Record<JobStatus, number>;
  workers: { id: string; lastSeenAt: string; ready: boolean }[];
  sources: { source: Source; sessionCount: number; lastCaptureAt: string | null }[];
  jobs: {
    id: string; source: Source; status: JobStatus; attempts: number;
    createdAt: string; startedAt: string | null; completedAt: string | null;
    queueMs: number | null; processingMs: number | null;
  }[];
  requests: { count: number; medianMs: number | null; p95Ms: number | null };
  events: { at: string; event: string; route: string; status: number; durationMs: number }[];
}

const delay = (ms: number) => new Promise<void>(resolve => setTimeout(resolve, ms));
const pollDelay = (started: number) => delay(performance.now() - started < 750 ? 100 : 500);
const time = new Intl.DateTimeFormat(undefined, { hour: "numeric", minute: "2-digit", second: "2-digit" });
const formatTime = (value: string) => time.format(new Date(value));
const duration = (value: number | null) => value === null ? "—" : `${Math.round(value)} ms`;
const formatAdvice = (value: string) => value
  .replace(/\b(TL|TM|TR|BL|BM|BR)\b/g, pocket => `${pocketNames[pocket]} pocket`)
  .replace("ghost point", "marked aim point").replace("≈", "about")
  .replace(/(\d+)°/g, (_, degrees: string) => `${degrees} ${degrees === "1" ? "degree" : "degrees"}`);

function State({ status }: { status: JobStatus }) {
  return <span className={`state state-${status}`}><i aria-hidden="true" />{stages[status]}</span>;
}

function Panel({ title, children, extra }: { title: string; children: ReactNode; extra?: ReactNode }) {
  return <section className="panel">
    <div className="panel-head"><h2>{title}</h2>{extra}</div>
    {children}
  </section>;
}

function Preview({ blob, alt, caption }: { blob: Blob; alt: string; caption: string }) {
  const [preview, setPreview] = useState<{ blob: Blob; url: string }>();
  useEffect(() => {
    const url = URL.createObjectURL(blob);
    setPreview({ blob, url });
    return () => URL.revokeObjectURL(url);
  }, [blob]);
  return <figure>
    <figcaption>{caption}</figcaption>
    {preview?.blob === blob && <img src={preview.url} alt={alt} />}
  </figure>;
}

function SimulationSummary({ simulation }: { simulation: Simulation }) {
  const labels: Record<Simulation["status"], string> = {
    simulated: "Simulated shot",
    fallback: "Geometric fallback",
    no_clear_pot: "No clear simulated pot",
  };
  return <p className="hint">
    <strong>{labels[simulation.status]}</strong>{simulation.reason ? ` · ${simulation.reason}` : ""}
  </p>;
}

async function loadSample() {
  try {
    const response = await fetch("/capture/sample.jpg", { signal: AbortSignal.timeout(10_000) });
    if (!response.ok) throw new Error("Sample unavailable");
    return [new File([await response.blob()], "sample_pool_table1.jpg", { type: "image/jpeg" })];
  } catch {
    throw new CaptureError("Could not load the sample. Reconnect and retry.", true);
  }
}

function Workspace() {
  const [felt, setFelt] = useState<Felt>("auto");
  const [simulate, setSimulate] = useState(false);
  const [autoSpeech, setAutoSpeech] = useState(false);
  const [result, setResult] = useState<Result>();
  const [selected, setSelected] = useState<string>();
  const [status, setStatus] = useState("Choose a capture source to begin.");
  const [problem, setProblem] = useState(false);
  const [audioStatus, setAudioStatus] = useState("");
  const [retry, setRetry] = useState(false);
  const [history, setHistory] = useState<HistoryEntry[]>([]);
  const [historyError, setHistoryError] = useState(false);
  const active = useRef<Batch | object>(null);
  const activeBatch = useRef<Batch>(null);
  const speaking = useRef<SpeechSynthesisUtterance>(null);
  const speechEnabled = useRef(false);
  const historyVersion = useRef(0);
  const originalNames = useRef(new Map<string, string>());
  const photoInput = useRef<HTMLInputElement>(null);
  const framesInput = useRef<HTMLInputElement>(null);

  function sayStatus(text: string, error = false) {
    setStatus(text);
    setProblem(error);
  }

  function stopSpeech() {
    speaking.current = null;
    if (canSpeak) speechSynthesis.cancel();
  }

  function play(owner: object, advice: string) {
    if (!canSpeak || active.current !== owner) return;
    stopSpeech();
    setAudioStatus("");
    const utterance = new SpeechSynthesisUtterance(advice);
    utterance.lang = "en";
    speaking.current = utterance;
    const failed = () => {
      if (active.current === owner && speaking.current === utterance) {
        setAudioStatus("Audio playback was unavailable. Try Play advice again or use the text below.");
      }
    };
    utterance.addEventListener("error", failed);
    utterance.addEventListener("end", () => {
      if (speaking.current === utterance) speaking.current = null;
    });
    try {
      speechSynthesis.speak(utterance);
    } catch {
      failed();
    }
  }

  async function refreshHistory() {
    const version = ++historyVersion.current;
    const responses = await Promise.allSettled(sources.map(async source => {
      const { jobs } = await client.jobs(source);
      return jobs.map(job => ({ source, job }));
    }));
    if (version !== historyVersion.current) return;
    setHistoryError(responses.some(response => response.status === "rejected"));
    setHistory(previous => responses.flatMap((response, index) => response.status === "fulfilled"
      ? response.value : previous.filter(entry => entry.source === sources[index]))
      .sort((a, b) => Date.parse(b.job.createdAt) - Date.parse(a.job.createdAt)));
  }

  useEffect(() => {
    const timer = setInterval(() => void refreshHistory(), 12_000);
    return () => {
      clearInterval(timer);
      historyVersion.current++;
      active.current = null;
      stopSpeech();
    };
  }, []);

  function publish(frame: Frame) {
    setResult({
      name: frame.name, source: frame.capture.source, original: frame.capture.file,
      job: frame.job, overlay: frame.overlay,
    });
  }

  async function run(batch: Batch) {
    if (active.current !== batch || batch.running) return;
    batch.running = true;
    setRetry(false);
    try {
      if (!batch.frames.length) {
        sayStatus("Preparing capture…");
        const files = await batch.load();
        if (active.current !== batch) return;
        if (!files.length) throw new CaptureError("Select an image first.");
        if (files.length > 12) throw new CaptureError("Select at most 12 frames per replay.");
        batch.frames = files.map(file => ({ capture: client.prepare(batch.source, file, batch.felt, batch.planner), name: file.name }));
      }
      while (batch.index < batch.frames.length) {
        const frame = batch.frames[batch.index];
        sayStatus(`Submitting capture ${batch.index + 1} of ${batch.frames.length}…`);
        publish(frame);
        frame.submission ??= await client.submit(frame.capture);
        if (active.current !== batch) return;
        const id = frame.submission.id;
        setSelected(id);
        originalNames.current.set(id, frame.name);
        void refreshHistory();
        const pollStarted = performance.now();
        const deadline = pollStarted + 120_000;
        while (!frame.job || !["completed", "failed"].includes(frame.job.status)) {
          if (performance.now() >= deadline) throw new CaptureError("Analysis is still pending. Retry to check its status.", true);
          frame.job = await client.job(frame.capture, id);
          if (active.current !== batch) return;
          sayStatus(`${stages[frame.job.status]} · Capture ${batch.index + 1} of ${batch.frames.length}`);
          publish(frame);
          if (frame.job.status === "completed" || frame.job.status === "failed") break;
          await pollDelay(pollStarted);
          if (active.current !== batch) return;
        }
        if (frame.job.overlayUrl && !frame.overlay) frame.overlay = await client.artifact(frame.capture, frame.job.overlayUrl);
        if (active.current !== batch) return;
        publish(frame);
        batch.index++;
        if (batch.index === batch.frames.length && speechEnabled.current && frame.job.result?.advice) {
          play(batch, formatAdvice(frame.job.result.advice));
        }
        void refreshHistory();
      }
      sayStatus(batch.source === "replay" ? "Replay finished." : "Capture finished.");
    } catch (error) {
      if (active.current !== batch) return;
      sayStatus(error instanceof Error ? error.message : "Capture could not be completed.", true);
      setRetry(error instanceof CaptureError && error.retryable);
    } finally {
      batch.running = false;
    }
  }

  function begin(source: Source, load: Batch["load"]) {
    const batch: Batch = { source, felt, planner: simulate ? "physics" : "geometry", load, frames: [], index: 0, running: false };
    active.current = activeBatch.current = batch;
    stopSpeech();
    setAudioStatus("");
    setResult(undefined);
    setSelected(undefined);
    void run(batch);
  }

  async function inspect({ source, job: { id, originalUrl } }: HistoryEntry) {
    const owner = {};
    active.current = owner;
    activeBatch.current = null;
    stopSpeech();
    setSelected(id);
    setRetry(false);
    setAudioStatus("");
    setResult(undefined);
    sayStatus("Loading saved analysis…");
    try {
      const [original, initial] = await Promise.all([
        client.artifact({ source }, originalUrl), client.job({ source }, id),
      ]);
      if (active.current !== owner) return;
      const name = originalNames.current.get(id) ?? "saved photo";
      let job = initial;
      const pollStarted = performance.now();
      const deadline = pollStarted + 120_000;
      while (job.status === "queued" || job.status === "processing") {
        setResult({ name, source, job, original });
        sayStatus(`Saved analysis · ${stages[job.status]}`);
        if (performance.now() >= deadline) return;
        await pollDelay(pollStarted);
        if (active.current !== owner) return;
        job = await client.job({ source }, id);
        if (active.current !== owner) return;
      }
      const overlay = job.overlayUrl ? await client.artifact({ source }, job.overlayUrl) : undefined;
      if (active.current !== owner) return;
      setResult({ name, source, job, original, overlay });
      sayStatus(`Saved analysis · ${stages[job.status]}`);
      void refreshHistory();
    } catch {
      if (active.current === owner) sayStatus("Could not load the saved analysis. Select the job to try again.", true);
    }
  }

  const recommendation = result?.job?.result?.advice;
  const finalAdvice = recommendation ? formatAdvice(recommendation) : result?.job?.error;
  const simulation = result?.job?.result?.simulation;
  const overlayCaption = simulation?.status === "simulated"
    ? "Predicted ball paths"
    : result?.job?.result?.rectified ? "Annotated top-down view" : "Analysis image";
  return <>
    <div className="page-heading">
      <h1>Analysis workspace</h1>
    </div>
    <div className="workbench">
      <aside className="controls">
        <Panel title="Capture">
          <div className="control-stack">
            <div className="control">
              <div className="control-title">Simulated wearable</div>
              <button className="primary" type="button" onClick={() => begin("simulated", loadSample)}>Capture sample</button>
            </div>
            <div className="control">
              <label htmlFor="photo">Local photo</label>
              <input id="photo" ref={photoInput} type="file" accept="image/png,image/jpeg" />
              <button type="button" onClick={() => {
                const files = Array.from(photoInput.current?.files ?? []);
                begin("upload", () => files);
              }}>Upload photo</button>
            </div>
            <div className="control">
              <label htmlFor="frames">Prerecorded frames</label>
              <input id="frames" ref={framesInput} type="file" accept="image/png,image/jpeg" multiple aria-describedby="frames-hint" />
              <p id="frames-hint" className="hint">Up to 12 frames in filename order.</p>
              <button type="button" onClick={() => {
                const files = Array.from(framesInput.current?.files ?? [])
                  .sort((a, b) => a.name < b.name ? -1 : Number(a.name > b.name));
                begin("replay", () => files);
              }}>Replay frames</button>
            </div>
          </div>
        </Panel>
        <Panel title="Capture settings">
          <div className="control-stack">
            <div className="control">
              <label htmlFor="felt">Table felt</label>
              <select id="felt" value={felt} onChange={event => setFelt(event.target.value as Felt)}>
                <option value="auto">Auto-detect</option><option value="green">Green</option><option value="blue">Blue</option>
              </select>
            </div>
            <label className="checkbox">
              <input type="checkbox" checked={simulate} onChange={event => setSimulate(event.target.checked)} />
              Simulate shot physics
            </label>
            <label className="checkbox">
              <input type="checkbox" disabled={!canSpeak} checked={autoSpeech} onChange={event => {
                speechEnabled.current = event.target.checked;
                setAutoSpeech(event.target.checked);
                if (!event.target.checked) stopSpeech();
              }} />
              Read advice aloud automatically
            </label>
            {!canSpeak && <p className="hint">Speech is unavailable in this browser.</p>}
          </div>
        </Panel>
      </aside>
      <div className="results">
        <Panel title={result ? "Analysis result" : "Table preview"} extra={result?.job && <State status={result.job.status} />}>
          <div className={`capture-notice${problem ? " capture-error" : ""}`}>
            <p id="capture-status" role="status">{status}</p>
            {retry && <button type="button" onClick={() => activeBatch.current && void run(activeBatch.current)}>Retry</button>}
          </div>
          {!result ? <figure className="sample-preview">
            <img src="/capture/sample.jpg" alt="Sample pool table" />
            <figcaption>Sample table</figcaption>
          </figure> : <>
            <div className="photo-details">
              <strong>{result.name}</strong><span>{sourceNames[result.source]}</span>
            </div>
            <div className="pair">
              <Preview blob={result.original} alt={`Original capture for ${result.name}`} caption="Original photo" />
              {result.overlay
                ? <Preview blob={result.overlay} alt={`Analysis overlay for ${result.name}`}
                  caption={overlayCaption} />
                : <div className="image-placeholder">{result.job?.status === "failed" ? "Analysis image unavailable" : "Waiting for analysis image"}</div>}
            </div>
            {finalAdvice && <div className="advice-panel">
              <div>
                <h3>{result.job?.status === "failed" ? "Analysis failed" : "Shot advice"}</h3><p>{finalAdvice}</p>
                {simulation && <SimulationSummary simulation={simulation} />}
              </div>
              {recommendation && canSpeak && <button type="button" onClick={() => {
                if (active.current) play(active.current, formatAdvice(recommendation));
              }}>Play advice</button>}
            </div>}
          </>}
          {audioStatus && <p className="audio-status" role="status">{audioStatus}</p>}
        </Panel>
        <Panel title="Session history" extra={<span className="subtle">{history.length} {history.length === 1 ? "job" : "jobs"}</span>}>
          {historyError && <p className="empty" role="status">Some session history is unavailable.</p>}
          {!history.length && !historyError && <p className="empty">Your captures will appear here.</p>}
          {!!history.length && <ul className="history">
            {history.map(entry => <li key={entry.job.id}>
              <button className={selected === entry.job.id ? "history-selected" : ""} type="button"
                aria-label={`View job ${entry.job.id}`} onClick={() => void inspect(entry)}>
                <span className="history-job"><strong>{originalNames.current.get(entry.job.id) ?? sourceNames[entry.source]}</strong>
                  <small>{entry.job.id.slice(0, 8)} · {formatTime(entry.job.createdAt)}</small>
                </span>
                <State status={entry.job.status} />
              </button>
            </li>)}
          </ul>}
        </Panel>
      </div>
    </div>
  </>;
}

function Engineering({ active }: { active: boolean }) {
  const [snapshot, setSnapshot] = useState<Snapshot>();
  const [failed, setFailed] = useState(false);
  useEffect(() => {
    if (!active) return;
    let timer: ReturnType<typeof setTimeout>;
    const abort = new AbortController();
    async function refresh() {
      try {
        const response = await fetch("/engineering/snapshot", {
          signal: AbortSignal.any([abort.signal, AbortSignal.timeout(5000)]),
        });
        if (!response.ok) throw new Error("Snapshot unavailable");
        const data: Snapshot = await response.json();
        if (!abort.signal.aborted) { setSnapshot(data); setFailed(false); }
      } catch {
        if (!abort.signal.aborted) setFailed(true);
      } finally {
        if (!abort.signal.aborted) timer = setTimeout(refresh, 5000);
      }
    }
    void refresh();
    return () => { abort.abort(); clearTimeout(timer); };
  }, [active]);
  const readyWorkers = snapshot?.workers.filter(worker => worker.ready).length ?? 0;
  return <>
    <div className="page-heading">
      <h1>Engineering dashboard</h1>
      {snapshot && <span className="updated">Updated {formatTime(snapshot.generatedAt)}</span>}
    </div>
    {failed && <p className="diagnostic-error" role="status">Engineering data is unavailable. {snapshot ? "Showing the last snapshot." : "Retrying automatically."}</p>}
    {!snapshot && !failed && <p className="empty" role="status">Loading engineering data…</p>}
    {snapshot && <>
      <div className="metrics">
        <Panel title="Queue depth"><div className="metric-body">
          <strong>{snapshot.queue.queued}</strong><span>queued jobs</span>
          <small>{snapshot.queue.processing} processing · {snapshot.queue.completed} completed · {snapshot.queue.failed} failed</small>
        </div></Panel>
        <Panel title="Worker health"><div className="metric-body">
          <strong>{readyWorkers}</strong><span>ready {readyWorkers === 1 ? "worker" : "workers"}</span>
          <small>{snapshot.workers.length} reporting</small>
        </div></Panel>
        <Panel title="Request latency"><div className="metric-body">
          <strong>{duration(snapshot.requests.medianMs)}</strong><span>median</span>
          <small>P95 {duration(snapshot.requests.p95Ms)} · {snapshot.requests.count} requests</small>
        </div></Panel>
      </div>
      <Panel title="Recent jobs">
        {!snapshot.jobs.length ? <p className="empty">No jobs submitted yet.</p> : <div className="table-scroll"><table>
          <thead><tr><th>Job</th><th>Source</th><th>Status</th><th>Attempts</th><th>Created</th><th>Started</th><th>Finished</th><th>Queue</th><th>Processing</th></tr></thead>
          <tbody>{snapshot.jobs.map(job => <tr key={job.id}>
            <td className="mono" title={job.id}>{job.id.slice(0, 8)}</td><td>{sourceNames[job.source]}</td>
            <td><State status={job.status} /></td><td>{job.attempts}</td><td>{formatTime(job.createdAt)}</td>
            <td>{job.startedAt ? formatTime(job.startedAt) : "—"}</td>
            <td>{job.completedAt ? formatTime(job.completedAt) : "—"}</td>
            <td>{duration(job.queueMs)}</td><td>{duration(job.processingMs)}</td>
          </tr>)}</tbody>
        </table></div>}
      </Panel>
      <div className="diagnostics">
        <div className="diagnostic-side">
          <Panel title="Workers">
            {!snapshot.workers.length ? <p className="empty">No worker heartbeats received.</p> : <ul className="workers">
              {snapshot.workers.map(worker => <li key={worker.id}>
                <div><strong className="mono" title={worker.id}>{worker.id.slice(0, 8)}</strong><small>Last seen {formatTime(worker.lastSeenAt)}</small></div>
                <span className={`worker-state ${worker.ready ? "worker-ready" : ""}`}>{worker.ready ? "Ready" : "Unavailable"}</span>
              </li>)}
            </ul>}
          </Panel>
          <Panel title="Capture sources">
            {!snapshot.sources.length ? <p className="empty">No capture sessions yet.</p> : <ul className="workers">
              {snapshot.sources.map(source => <li key={source.source}>
                <div><strong>{sourceNames[source.source]}</strong>
                  <small>{source.lastCaptureAt ? `Last capture ${formatTime(source.lastCaptureAt)}` : "No captures submitted"}</small>
                </div>
                <small>{source.sessionCount} {source.sessionCount === 1 ? "session" : "sessions"}</small>
              </li>)}
            </ul>}
          </Panel>
        </div>
        <Panel title="Request events">
          {!snapshot.events.length ? <p className="empty">No request events recorded.</p> : <div className="table-scroll"><table>
            <thead><tr><th>Time</th><th>Event</th><th>Route</th><th>Status</th><th>Duration</th></tr></thead>
            <tbody>{snapshot.events.map((event, index) => <tr key={`${event.at}-${index}`}>
              <td>{formatTime(event.at)}</td><td>{event.event.replaceAll("_", " ")}</td><td className="mono">{event.route}</td>
              <td>{event.status}</td><td>{duration(event.durationMs)}</td>
            </tr>)}</tbody>
          </table></div>}
        </Panel>
      </div>
    </>}
  </>;
}

const getView = (): View => location.pathname === "/engineering" ? "engineering" : "workspace";

function App() {
  const [view, setView] = useState(getView);
  useEffect(() => {
    const navigate = () => setView(getView());
    window.addEventListener("popstate", navigate);
    return () => window.removeEventListener("popstate", navigate);
  }, []);
  function navigate(event: MouseEvent<HTMLAnchorElement>, next: View) {
    if (event.ctrlKey || event.metaKey || event.shiftKey || event.altKey || event.button !== 0) return;
    event.preventDefault();
    if (next === view) return;
    window.history.pushState({}, "", event.currentTarget.href);
    setView(next);
  }
  return <>
    <header className="topbar">
      <div className="topbar-inner">
        <a className="brand" href="/" onClick={event => navigate(event, "workspace")}><span aria-hidden="true" />CueVision</a>
        <nav aria-label="Primary">
          <a href="/" aria-current={view === "workspace" ? "page" : undefined} onClick={event => navigate(event, "workspace")}>Workspace</a>
          <a href="/engineering" aria-current={view === "engineering" ? "page" : undefined} onClick={event => navigate(event, "engineering")}>Engineering</a>
        </nav>
      </div>
    </header>
    <main className="page">
      <div hidden={view !== "workspace"}><Workspace /></div>
      <div hidden={view !== "engineering"}><Engineering active={view === "engineering"} /></div>
    </main>
  </>;
}

const root = document.getElementById("root");
if (root) createRoot(root).render(<App />);
