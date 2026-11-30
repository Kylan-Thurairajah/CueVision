import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";

const beforePath = process.argv[2] ?? "benchmarks/workspace-before.json";
const afterPath = process.argv[3] ?? "benchmarks/workspace-after.json";
const [before, after] = await Promise.all([beforePath, afterPath].map(async path =>
  JSON.parse(await readFile(path, "utf8"))));

assert.deepEqual(after.environment, before.environment, "Browser environment changed");
assert.deepEqual(after.fixtures, before.fixtures, "Input fixtures changed");
assert.equal(after.results.length, before.results.length, "Workload count changed");

for (const [index, previous] of before.results.entries()) {
  const current = after.results[index];
  const schedule = ({ name, concurrency, warmups, captures }) => ({ name, concurrency, warmups, captures });
  assert.deepEqual(schedule(current), schedule(previous), "Workload schedule changed");
  assert.equal(previous.completed, previous.captures, "Baseline captures failed");
  assert.equal(current.completed, current.captures, "Comparison captures failed");
  const result = ({ fixture, source, outcome, advice, original, overlay }) =>
    ({ fixture, source, outcome, advice, original, overlay });
  assert.deepEqual(current.samples.map(result), previous.samples.map(result), "A visible result changed");

  console.log(`\n${previous.name} (${previous.completed} successful captures per run)`);
  console.table(Object.fromEntries(Object.entries(previous.summaryMs).map(([metric, baseline]) => {
    const { median, p95, samples } = current.summaryMs[metric];
    assert.equal(samples, baseline.samples, `${metric} sample count changed`);
    return [metric, {
      beforeMedian: baseline.median, afterMedian: median, beforeP95: baseline.p95, afterP95: p95,
      medianReductionPercent: baseline.median ? Number((100 * (baseline.median - median) / baseline.median).toFixed(1)) : null,
    }];
  })));
  console.log(`Throughput: ${previous.throughputPerSecond} → ${current.throughputPerSecond} captures/sec`);
  console.log(`Status GETs per capture: median ${previous.statusGets.median} → ${current.statusGets.median}, P95 ${previous.statusGets.p95} → ${current.statusGets.p95}`);
}
