import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { readdir } from "node:fs/promises";
import test from "node:test";
import { fileURLToPath } from "node:url";

const root = fileURLToPath(new URL("../../../", import.meta.url));
const base = process.env.CUEVISION_TEST_URL ?? "http://127.0.0.1:8081";

function compose(...args) {
  return execFileSync("docker", ["compose", ...args], {
    cwd: root, encoding: "utf8", timeout: 10_000,
  }).trim();
}

async function get(path) {
  const response = await fetch(new URL(path, base), { signal: AbortSignal.timeout(5000) });
  assert.equal(response.status, 200, path);
  return response;
}

test("Compose readiness includes a functioning API, migrated database, and active worker", async () => {
  const config = JSON.parse(compose("config", "--format", "json"));
  assert.equal(config.networks.pipeline.internal, true);
  assert.deepEqual(config.services.backend.ports.map(port => port.host_ip), ["127.0.0.1"]);
  for (const name of ["postgres", "redis", "analysis", "worker"]) {
    assert.equal(config.services[name].ports?.length ?? 0, 0, name);
  }

  const output = compose("ps", "--format", "json");
  const services = output.startsWith("[")
    ? JSON.parse(output)
    : output.split(/\r?\n/).filter(Boolean).map(line => JSON.parse(line));
  for (const name of ["postgres", "redis", "analysis", "backend", "worker"]) {
    assert.equal(services.find(service => service.Service === name)?.Health, "healthy", name);
  }
  assert.deepEqual(await (await get("/ready")).json(), { status: "ok" });
  const snapshot = await (await get("/engineering/snapshot")).json();
  assert.ok(snapshot.workers.some(worker => worker.ready), "no ready worker in the snapshot");
  assert.match(await (await get("/")).text(), /\/dashboard\/app\.js/);
  assert.match((await get("/dashboard/app.js")).headers.get("content-type"), /javascript/);

  const migrations = (await readdir(new URL("../migrations/", import.meta.url)))
    .filter(name => /^\d+_[a-z0-9_]+\.sql$/.test(name)).sort();
  const applied = compose("exec", "-T", "postgres", "psql", "-XAt", "-v", "ON_ERROR_STOP=1",
    "-U", "cuevision", "-d", "cuevision", "-c", "SELECT name FROM schema_migrations ORDER BY name");
  assert.deepEqual(applied.split(/\r?\n/), migrations);
});
