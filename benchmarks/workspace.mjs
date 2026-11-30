import { createHash } from "node:crypto";
import { execFileSync } from "node:child_process";
import { readFile, writeFile } from "node:fs/promises";
import { createRequire } from "node:module";
import { arch, cpus, platform, release, totalmem } from "node:os";
import { basename, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const require = createRequire(new URL("../apps/backend/package.json", import.meta.url));
const { chromium } = require("playwright-core");
const playwrightVersion = require("playwright-core/package.json").version;
const workspace = new URL("/", process.env.CUEVISION_WORKFLOW_URL ?? "http://127.0.0.1:8081").href;
const fixture = await readFile(new URL("../sample_pool_table1.jpg", import.meta.url));
const viewport = { width: 1280, height: 900 };
const chromeArgs = [
  "--disable-background-timer-throttling",
  "--disable-backgrounding-occluded-windows",
  "--disable-renderer-backgrounding",
];
const workloads = [
  { name: "sequential", concurrency: 1, warmups: 6, captures: 36 },
  { name: "concurrent", concurrency: 4, warmups: 12, captures: 36 },
];

function round(value) {
  return Number(value.toFixed(2));
}

function summarize(values) {
  const sorted = values.filter(Number.isFinite).toSorted((a, b) => a - b);
  if (!sorted.length) return null;
  const middle = Math.floor(sorted.length / 2);
  const median = sorted.length % 2 ? sorted[middle] : (sorted[middle - 1] + sorted[middle]) / 2;
  return { samples: sorted.length, median: round(median), p95: round(sorted[Math.ceil(0.95 * sorted.length) - 1]) };
}

async function prepareFixtures(context) {
  const page = await context.newPage();
  try {
    const transform = await page.evaluate(async base64 => {
      const image = new Image();
      image.src = `data:image/jpeg;base64,${base64}`;
      await image.decode();
      const variants = [
        { name: "sample-small.jpg", scale: 0.75, quality: 0.85 },
        { name: "sample-large.jpg", scale: 1.5, quality: 0.92 },
      ];
      const photos = variants.map(({ name, scale, quality }) => {
        const canvas = document.createElement("canvas");
        canvas.width = Math.round(image.naturalWidth * scale);
        canvas.height = Math.round(image.naturalHeight * scale);
        const ctx = canvas.getContext("2d");
        ctx.imageSmoothingQuality = "high";
        ctx.drawImage(image, 0, 0, canvas.width, canvas.height);
        return { name, type: "image/jpeg", scale, quality, width: canvas.width, height: canvas.height,
          encoded: canvas.toDataURL("image/jpeg", quality).split(",")[1] };
      });
      const canvas = document.createElement("canvas");
      canvas.width = 1064;
      canvas.height = 552;
      const ctx = canvas.getContext("2d");
      ctx.fillStyle = "#422617";
      ctx.fillRect(0, 0, canvas.width, canvas.height);
      ctx.fillStyle = "#16703e";
      ctx.fillRect(20, 20, 1024, 512);
      const balls = [[800, 370, "#ffffff"], [640, 230, "#ffd312"], [420, 360, "#e84f4f"]];
      for (const [x, y, color] of balls) {
        ctx.beginPath();
        ctx.arc(x, y, 18, 0, Math.PI * 2);
        ctx.fillStyle = color;
        ctx.fill();
      }
      return [...photos, {
        name: "synthetic-table.png", type: "image/png", width: canvas.width, height: canvas.height, balls,
        encoded: canvas.toDataURL("image/png").split(",")[1],
      }];
    }, fixture.toString("base64"));
    return [
      { name: "sample_pool_table1.jpg", type: "image/jpeg", source: "simulated", buffer: fixture },
      ...transform.map(({ encoded, ...metadata }) => ({
        ...metadata, source: "upload", buffer: Buffer.from(encoded, "base64"),
      })),
    ];
  } finally {
    await page.close();
  }
}

async function prepareCapture(page, photo) {
  await page.goto(workspace);
  const simulate = photo.source === "simulated";
  if (!simulate) {
    await page.locator("#photo").setInputFiles({
      name: photo.name, mimeType: photo.type, buffer: photo.buffer,
    });
  }
  await page.getByRole("checkbox", { name: "Read advice aloud automatically" }).check();
  const button = page.getByRole("button", { name: simulate ? "Capture sample" : "Upload photo", exact: true });
  await button.evaluate(element => {
    const adviceSelector = ".advice-panel p";
    const status = document.querySelector("#capture-status");
    const afterPaint = () => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)));

    element.addEventListener("click", () => {
      performance.clearResourceTimings();
      const start = performance.now();
      let advicePaint;
      const observer = new MutationObserver(() => {
        const advice = document.querySelector(adviceSelector)?.textContent;
        if (advice && !advicePaint) advicePaint = afterPaint().then(() => performance.now() - start);
        const original = document.querySelector('img[alt^="Original capture"]');
        const overlay = document.querySelector('img[alt^="Analysis overlay"]');
        if (status.textContent !== "Capture finished." || !original || !overlay || !advicePaint) return;
        observer.disconnect();
        void (async () => {
          await Promise.all([original.decode(), overlay.decode()]);
          await afterPaint();
          const clickToPreviewsMs = performance.now() - start;
          const resources = performance.getEntriesByType("resource").map(entry => ({
            path: new URL(entry.name).pathname, duration: entry.duration, responseEnd: entry.responseEnd,
          }));
          const latest = pattern => resources.findLast(entry => pattern.test(entry.path));
          const polls = resources.filter(entry => /^\/jobs\/[0-9a-f-]+$/.test(entry.path));
          window.benchmarkCapture = {
            advice,
            speech: window.benchmarkSpeech?.text,
            timings: {
              clickToAdviceMs: await advicePaint,
              clickToPreviewsMs,
              clickToSpeechDispatchMs: window.benchmarkSpeech ? window.benchmarkSpeech.at - start : null,
              sampleFetchMs: latest(/^\/capture\/sample\.jpg$/)?.duration ?? null,
              sessionMs: latest(/^\/sessions$/)?.duration ?? null,
              submitMs: resources.find(entry => entry.path === "/jobs")?.duration ?? null,
              pollHttpMs: polls.reduce((sum, entry) => sum + entry.duration, 0),
              completedResponseToPreviewsMs: clickToPreviewsMs - (polls.at(-1).responseEnd - start),
              overlayMs: latest(/^\/jobs\/[0-9a-f-]+\/overlay$/)?.duration ?? null,
            },
            polls: polls.length,
            original: { width: original.naturalWidth, height: original.naturalHeight },
            overlay: { width: overlay.naturalWidth, height: overlay.naturalHeight },
          };
        })().catch(error => { window.benchmarkCapture = { error: error.message }; });
      });
      observer.observe(document.querySelector("main"), { childList: true, subtree: true, characterData: true });
    }, { capture: true, once: true });
  });
  return button;
}

async function capture(page, button, photo) {
  const started = performance.now();
  try {
    const completed = page.waitForResponse(async response => {
      if (!response.ok() || response.request().method() !== "GET"
        || !/^\/jobs\/[0-9a-f-]+$/.test(new URL(response.url()).pathname)) return false;
      const { status } = await response.json();
      return status === "completed" || status === "failed";
    });
    const observation = page.waitForFunction(() => window.benchmarkCapture, null, { polling: 20 })
      .then(handle => handle.jsonValue());
    const [response, measured] = await Promise.all([completed, observation, button.click()]);
    const job = await response.json();
    if (measured.error) throw new Error(measured.error);
    if (!job.result?.best || !measured.advice.includes(`Pot ball #${job.result.best.object_idx} `)
      || measured.speech !== measured.advice || measured.overlay.width !== job.result.overlay_width
      || measured.overlay.height !== job.result.overlay_height) {
      throw new Error(`Result integrity failed (${job.status}, ${job.result?.outcome})`);
    }
    const { timings, polls, original, overlay, advice } = measured;
    return {
      fixture: photo.name, source: photo.source, outcome: job.result.outcome, advice, polls, original, overlay,
      timings: {
        ...timings,
        queueMs: Date.parse(job.startedAt) - Date.parse(job.createdAt),
        workerMs: Date.parse(job.completedAt) - Date.parse(job.attemptStartedAt ?? job.startedAt),
      },
    };
  } catch (error) {
    return { fixture: photo.name, source: photo.source, error: error.message.split("\n")[0], elapsedMs: round(performance.now() - started) };
  }
}

async function runWorkload(contexts, photos, workload) {
  const { name, concurrency, warmups, captures } = workload;
  const pages = await Promise.all(contexts.slice(0, concurrency).map(context => context.newPage()));
  const samples = [];
  const batchWallMs = [];
  let failures = 0;
  try {
    for (let offset = -warmups; offset < captures; offset += concurrency) {
      const batch = pages.map((page, index) => {
        const photo = photos[((offset + index) % photos.length + photos.length) % photos.length];
        return { photo, page };
      });
      const buttons = await Promise.all(batch.map(({ page, photo }) => prepareCapture(page, photo)));
      const started = performance.now();
      const results = await Promise.all(batch.map(({ page, photo }, index) => capture(page, buttons[index], photo)));
      const elapsed = performance.now() - started;
      const failed = results.filter(result => result.error);
      if (offset < 0) {
        if (failed.length) throw new Error(`${name} warmup failed: ${JSON.stringify(failed)}`);
      } else {
        failures += failed.length;
        samples.push(...results);
        batchWallMs.push(round(elapsed));
      }
    }
    const completed = samples.filter(sample => !sample.error);
    const summaryMs = Object.fromEntries(Object.keys(completed[0]?.timings ?? {}).map(metric =>
      [metric, summarize(completed.map(sample => sample.timings[metric]))]));
    return {
      ...workload, failures,
      completed: completed.length,
      throughputPerSecond: round(completed.length / (batchWallMs.reduce((sum, ms) => sum + ms, 0) / 1000)),
      statusGets: summarize(completed.map(sample => sample.polls)),
      summaryMs, batchWallMs, samples,
    };
  } finally {
    await Promise.all(pages.map(page => page.close()));
  }
}

const output = resolve(process.argv[2] ?? "benchmarks/workspace.local.json");
const sha256 = bytes => createHash("sha256").update(bytes).digest("hex");
async function deployedAsset(path) {
  const response = await fetch(new URL(path, workspace));
  if (!response.ok) throw new Error(`${path} returned HTTP ${response.status}`);
  return Buffer.from(await response.arrayBuffer());
}
const deployedBundle = sha256(await deployedAsset("/dashboard/app.js"));
if (sha256(await deployedAsset("/capture/sample.jpg")) !== sha256(fixture)) {
  throw new Error("Deployed shutter sample differs from the local fixture");
}
const gitHead = execFileSync("git", ["rev-parse", "HEAD"], {
  cwd: fileURLToPath(new URL("../", import.meta.url)), encoding: "utf8",
}).trim();
async function launchClient(browsers) {
  const browser = await chromium.launch({ executablePath: process.env.CUEVISION_BROWSER_PATH, args: chromeArgs });
  browsers.push(browser);
  const context = await browser.newContext({ viewport });
  context.setDefaultTimeout(15_000);
  await context.addInitScript(() => {
    Object.defineProperty(window, "speechSynthesis", {
      value: {
        cancel() {},
        speak(utterance) { window.benchmarkSpeech = { text: utterance.text, at: performance.now() }; },
      },
    });
  });
  return { browser, context };
}

const browsers = [];
try {
  const first = await launchClient(browsers);
  const photos = await prepareFixtures(first.context);
  const results = [];
  for (const workload of workloads) {
    const extras = await Promise.all(Array.from({ length: workload.concurrency - 1 }, () => launchClient(browsers)));
    const clients = [first, ...extras];
    try {
      const result = await runWorkload(clients.map(client => client.context), photos, workload);
      results.push(result);
      console.log(`${workload.name}: ${result.completed}/${workload.captures} completed, ${result.throughputPerSecond} captures/sec`);
      console.table(result.summaryMs);
    } finally {
      await Promise.all(extras.map(client => client.browser.close()));
    }
  }
  await writeFile(output, `${JSON.stringify({
    recordedAt: new Date().toISOString(), workspace, label: basename(output, ".json"),
    deployedBundleSha256: deployedBundle, gitHead,
    environment: {
      os: `${platform()} ${release()} ${arch()}`, cpu: cpus()[0]?.model.trim(), logicalProcessors: cpus().length,
      memoryBytes: totalmem(), node: process.version, chrome: first.browser.version(), playwright: playwrightVersion, viewport,
      clients: "independent headless Chrome instances",
    },
    fixtures: photos.map(({ buffer, ...photo }) => ({
      ...photo, bytes: buffer.length, sha256: sha256(buffer),
    })),
    results,
  }, null, 2)}\n`);
  console.log(`Saved ${output}`);
  if (results.some(result => result.failures)) process.exitCode = 1;
} finally {
  await Promise.all(browsers.map(browser => browser.close()));
}
