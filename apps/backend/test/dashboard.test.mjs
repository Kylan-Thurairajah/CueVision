import assert from "node:assert/strict";
import { createRequire } from "node:module";
import { readFile } from "node:fs/promises";
import test from "node:test";

const baseUrl = process.env.CUEVISION_WORKFLOW_URL;
const executablePath = process.env.CUEVISION_BROWSER_PATH;
const require = createRequire(import.meta.url);
const options = { skip: !baseUrl, timeout: 45_000 };
const phone = { width: 375, height: 812 };
const sample = new URL("../../../sample_pool_table1.jpg", import.meta.url);

async function withPage(callback, viewport) {
  const { chromium } = require(process.env.CUEVISION_PLAYWRIGHT_PATH ?? "playwright-core");
  const browser = await chromium.launch({ executablePath });
  try {
    const page = await browser.newPage({ viewport });
    page.setDefaultTimeout(12_000);
    const errors = [];
    page.on("pageerror", error => errors.push(error.message));
    await callback(page);
    assert.deepEqual(errors, []);
  } finally {
    await browser.close();
  }
}

async function captureSample(page) {
  const submitted = page.waitForResponse(response =>
    new URL(response.url()).pathname === "/jobs" && response.request().method() === "POST");
  await page.getByRole("button", { name: "Capture sample", exact: true }).click();
  const response = await submitted;
  assert.equal(response.status(), 202);
  const { id } = await response.json();
  await page.getByText("Capture finished.", { exact: true }).waitFor();
  await page.getByRole("button", { name: `View job ${id}`, exact: true }).waitFor();
  return id;
}

async function assertDecoded(page, alt) {
  const preview = page.getByRole("img", { name: alt, exact: true });
  await preview.waitFor();
  await page.waitForFunction(name => Array.from(document.images).some(
    image => image.alt === name && image.complete && image.naturalWidth > 0,
  ), alt);
}

async function assertFitsViewport(page) {
  const layout = await page.evaluate(() => ({
    content: document.documentElement.scrollWidth,
    viewport: document.documentElement.clientWidth,
  }));
  assert.ok(layout.content <= layout.viewport, JSON.stringify(layout));
}

test("the mobile analysis workspace captures a real result and reopens session history", options, async () => {
  await withPage(async page => {
    await page.goto(new URL("/", baseUrl).href);
    await page.getByRole("heading", { name: "Analysis workspace", exact: true }).waitFor();
    await page.getByRole("heading", { name: "Session history", exact: true }).waitFor();
    assert.equal(await page.getByRole("button", { name: /^View job / }).count(), 0);
    await assertFitsViewport(page);

    const firstId = await captureSample(page);
    await assertDecoded(page, "Original capture for sample_pool_table1.jpg");
    await assertDecoded(page, "Analysis overlay for sample_pool_table1.jpg");
    await page.getByRole("button", { name: "Play advice", exact: true }).waitFor();
    assert.match(await page.locator("main").textContent(), /pot ball/i);

    const secondId = await captureSample(page);
    assert.notEqual(firstId, secondId);
    assert.equal(await page.getByRole("button", { name: /^View job / }).count(), 2);

    const original = page.waitForResponse(response =>
      new URL(response.url()).pathname === `/jobs/${firstId}/original`);
    const overlay = page.waitForResponse(response =>
      new URL(response.url()).pathname === `/jobs/${firstId}/overlay`);
    await page.getByRole("button", { name: `View job ${firstId}`, exact: true }).click();
    assert.equal((await original).status(), 200);
    assert.equal((await overlay).status(), 200);
    await page.getByRole("button", { name: "Play advice", exact: true }).waitFor();
    await assertFitsViewport(page);
  }, phone);
});

test("the engineering dashboard shows the job and telemetry from the running stack", options, async () => {
  await withPage(async page => {
    await page.goto(new URL("/", baseUrl).href);
    const id = await captureSample(page);
    const received = page.waitForResponse(response =>
      new URL(response.url()).pathname === "/engineering/snapshot" && response.ok());
    await page.getByRole("link", { name: "Engineering", exact: true }).click();
    const snapshot = await (await received).json();

    await page.getByRole("heading", { name: "Engineering dashboard", exact: true }).waitFor();
    await page.getByText("Queue depth", { exact: true }).waitFor();
    await page.getByText("Worker health", { exact: true }).waitFor();
    await page.getByText("Request latency", { exact: true }).waitFor();
    await page.getByRole("heading", { name: "Recent jobs", exact: true }).waitFor();
    await page.getByRole("heading", { name: "Request events", exact: true }).waitFor();
    await page.getByRole("heading", { name: "Capture sources", exact: true }).waitFor();
    const job = snapshot.jobs.find(candidate => candidate.id === id);
    assert.ok(job, "The engineering API did not return the job just submitted");
    assert.equal(job.status, "completed");
    assert.equal(job.source, "simulated");
    assert.equal(job.attempts, 1);
    const source = snapshot.sources.find(candidate => candidate.source === job.source);
    assert.ok(source?.sessionCount >= 1);
    assert.ok(Date.parse(source.lastCaptureAt) >= Date.parse(job.createdAt));
    assert.ok(Number.isFinite(job.queueMs) && job.queueMs >= 0);
    assert.ok(Number.isFinite(job.processingMs) && job.processingMs >= 0);
    assert.ok(snapshot.queue.completed >= 1);
    assert.ok(snapshot.workers.some(worker => worker.ready));
    assert.ok(snapshot.requests.count > 0);
    assert.ok(Number.isFinite(snapshot.requests.medianMs) && Number.isFinite(snapshot.requests.p95Ms));
    assert.ok(snapshot.requests.p95Ms >= snapshot.requests.medianMs);
    assert.ok(snapshot.events.some(event => event.route === "POST /jobs" && event.status === 202));
    const row = page.getByRole("row").filter({ has: page.locator(`[title="${id}"]`) });
    await row.waitFor();
    assert.match(await row.textContent(), /completed/i);
    assert.match(await row.textContent(), /simulated/i);
    await page.getByRole("link", { name: "Workspace", exact: true }).click();
    await page.getByRole("button", { name: `View job ${id}`, exact: true }).waitFor();
  });
});

test("engineering reports an unavailable snapshot and recovers when telemetry returns", options, async () => {
  await withPage(async page => {
    const firstSnapshot = Promise.withResolvers();
    let first = true;
    await page.route("**/engineering/snapshot", async route => {
      if (first) {
        first = false;
        await firstSnapshot.promise;
        await route.abort("failed");
      } else {
        await route.continue();
      }
    });
    try {
      await page.goto(new URL("/engineering", baseUrl).href);
      await page.getByText(/loading engineering data/i).waitFor();
    } finally {
      firstSnapshot.resolve();
    }
    const unavailable = page.getByText(/^Engineering data is unavailable\./);
    await unavailable.waitFor();
    await page.getByText("Queue depth", { exact: true }).waitFor();
    await unavailable.waitFor({ state: "hidden" });
    await assertFitsViewport(page);
  }, phone);
});

test("the analysis workspace explains both no-shot results and invalid image failures", options, async () => {
  await withPage(async page => {
    await page.goto(new URL("/", baseUrl).href);
    const blankPng = await page.evaluate(() => {
      const canvas = document.createElement("canvas");
      canvas.width = canvas.height = 32;
      const context = canvas.getContext("2d");
      context.fillStyle = "black";
      context.fillRect(0, 0, 32, 32);
      return canvas.toDataURL().split(",")[1];
    });
    const input = page.getByLabel("Local photo", { exact: true });
    const upload = page.getByRole("button", { name: "Upload photo", exact: true });
    await input.setInputFiles({ name: "blank.png", mimeType: "image/png", buffer: Buffer.from(blankPng, "base64") });
    await upload.click();
    await page.getByText(/could not find the table/i).waitFor();
    await assertDecoded(page, "Original capture for blank.png");

    await input.setInputFiles({
      name: "corrupt.jpg", mimeType: "image/jpeg", buffer: Buffer.from([0xff, 0xd8, 0xff, 0xe0]),
    });
    await upload.click();
    await page.getByText(/image was rejected by the analysis service/i).waitFor();
    assert.equal(await page.getByRole("button", { name: "Play advice", exact: true }).count(), 0);
  });
});

test("an older same-session result cannot replace the active advice or speak after it", options, async () => {
  await withPage(async page => {
    await page.addInitScript(() => {
      window.cueVisionUtterances = [];
      Object.defineProperties(window.speechSynthesis, {
        cancel: { value() {} },
        speak: { value(utterance) { window.cueVisionUtterances.push(utterance.text); } },
      });
    });
    const release = Promise.withResolvers();
    const jobPath = /^\/jobs\/[0-9a-f-]+$/;
    let holding = false;
    await page.route(/\/jobs\/[0-9a-f-]+$/, async route => {
      if (holding) {
        await route.continue();
        return;
      }
      holding = true;
      await release.promise;
      await route.fulfill({ response: await route.fetch() });
    });

    const bytes = await readFile(sample);
    const input = page.getByLabel("Local photo", { exact: true });
    const upload = page.getByRole("button", { name: "Upload photo", exact: true });
    async function putPhoto(name) {
      await input.setInputFiles({ name, mimeType: "image/jpeg", buffer: bytes });
      await upload.click();
    }

    try {
      await page.goto(new URL("/", baseUrl).href);
      await page.getByRole("checkbox", { name: "Read advice aloud automatically" }).check();
      const olderRequest = page.waitForRequest(request =>
        request.method() === "GET" && jobPath.test(new URL(request.url()).pathname));
      await putPhoto("older.jpg");
      const olderUrl = (await olderRequest).url();
      await putPhoto("newer.jpg");
      await page.getByText("Capture finished.", { exact: true }).waitFor();
      await assertDecoded(page, "Analysis overlay for newer.jpg");
      const utterances = await page.evaluate(() => window.cueVisionUtterances);
      assert.equal(utterances.length, 1);

      const olderResponse = page.waitForResponse(response => response.url() === olderUrl);
      release.resolve();
      assert.equal((await (await olderResponse).json()).status, "completed");
      await page.evaluate(() => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve))));
      assert.equal(await page.getByRole("img", { name: "Analysis overlay for older.jpg", exact: true }).count(), 0);
      await assertDecoded(page, "Analysis overlay for newer.jpg");
      assert.deepEqual(await page.evaluate(() => window.cueVisionUtterances), utterances);
    } finally {
      release.resolve();
    }
  });
});
