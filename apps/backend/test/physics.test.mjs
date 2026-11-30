import assert from "node:assert/strict";
import { createRequire } from "node:module";
import test from "node:test";

const base = process.env.CUEVISION_WORKFLOW_URL;
const require = createRequire(import.meta.url);

test("the workspace runs physics through the real job pipeline and preserves idempotency", {
  skip: !base, timeout: 45_000,
}, async () => {
  const { chromium } = require(process.env.CUEVISION_PLAYWRIGHT_PATH ?? "playwright-core");
  const browser = await chromium.launch({ executablePath: process.env.CUEVISION_BROWSER_PATH });
  try {
    const page = await browser.newPage();
    page.setDefaultTimeout(15_000);
    const errors = [];
    page.on("pageerror", error => errors.push(error.message));
    await page.goto(new URL("/", base).href);
    const png = await page.evaluate(() => {
      const canvas = document.createElement("canvas");
      canvas.width = 1060;
      canvas.height = 540;
      const ctx = canvas.getContext("2d");
      ctx.fillStyle = "black";
      ctx.fillRect(0, 0, 1060, 540);
      ctx.fillStyle = "rgb(0, 128, 0)";
      ctx.fillRect(20, 20, 1020, 500);
      for (const [y, color] of [[350, "rgb(255, 250, 235)"], [193, "rgb(240, 40, 25)"]]) {
        ctx.fillStyle = color;
        ctx.beginPath();
        ctx.arc(530, y, 18, 0, 2 * Math.PI);
        ctx.fill();
      }
      return canvas.toDataURL().split(",")[1];
    });
    const file = {
      name: "direct-shot.png", mimeType: "image/png", buffer: Buffer.from(png, "base64"),
    };
    await page.locator("#felt").selectOption("green");
    await page.getByRole("checkbox", { name: "Simulate shot physics", exact: true }).check();
    await page.locator("#photo").setInputFiles(file);
    const submitted = page.waitForResponse(response =>
      response.request().method() === "POST" && new URL(response.url()).pathname === "/jobs");
    await page.getByRole("button", { name: "Upload photo", exact: true }).click();
    const receipt = await submitted;
    assert.equal(receipt.status(), 202);
    assert.equal(new URL(receipt.url()).searchParams.get("planner"), "physics");
    const { id } = await receipt.json();
    await page.getByText("Capture finished.", { exact: true }).waitFor();
    await page.getByText("Simulated shot", { exact: true }).waitFor();
    await page.getByText("Predicted ball paths", { exact: true }).waitFor();
    await page.waitForFunction(() => Array.from(document.images).some(image =>
      image.alt.endsWith("direct-shot.png") && image.alt.includes("overlay") && image.complete && image.naturalWidth > 0));

    const bearer = await receipt.request().headerValue("authorization");
    const key = await receipt.request().headerValue("idempotency-key");
    assert.ok(bearer && key);
    const authorization = { Authorization: bearer };
    const stored = await page.request.get(new URL(`/jobs/${id}`, base).href, { headers: authorization });
    assert.equal(stored.status(), 200);
    const job = await stored.json();
    assert.equal(job.status, "completed");
    assert.equal(job.result.outcome, "recommendation");
    assert.equal(job.result.simulation.status, "simulated");
    assert.ok(job.result.simulation.cue_path.length > 1);
    assert.ok(job.result.simulation.object_path.length > 1);

    const geometry = await page.request.post(new URL("/jobs?felt=green&planner=geometry", base).href, {
      headers: { ...authorization, "Idempotency-Key": key },
      multipart: { file },
    });
    assert.equal(geometry.status(), 409);
    assert.equal((await geometry.json()).error.code, "idempotency_conflict");
    assert.deepEqual(errors, []);
  } finally {
    await browser.close();
  }
});
