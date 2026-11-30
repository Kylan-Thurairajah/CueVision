# React workspace benchmark

The benchmark drives the public React workspace in headless Chrome against the real Compose backend, PostgreSQL, Redis, worker, and analysis service. It keeps the schedule, browser configuration and image bytes constant between runs. It verifies every measured job's visible target ball, annotation dimensions, and speech text against the result.

## Reproduce

From the repository root, start the stack, install the locked browser driver, and point it at your Chrome executable.

```powershell
docker compose up --build --wait
npm.cmd --prefix apps/backend ci
$env:CUEVISION_BROWSER_PATH = 'C:\Program Files\Google\Chrome\Application\chrome.exe'
$env:CUEVISION_WORKFLOW_URL = 'http://127.0.0.1:8081'
node benchmarks/workspace.mjs
```

The default output is `benchmarks/workspace.local.json`. Pass an alternate path as the first argument. Use the same browser build for both measurements and check the fixture digests. The JSON records the deployed JavaScript bundle's digest and the checkout's Git HEAD. HEAD alone does not identify a build from a dirty worktree.

To regenerate the before/after comparison, use a clean, disposable checkout containing the optimized code and the baseline patch. Run the following in the same PowerShell session after configuring Chrome as above. This uses a separate Compose project and port.

```powershell
$env:COMPOSE_PROJECT_NAME = 'cuevision-benchmark'
$env:CUEVISION_PORT = '18084'
$env:CUEVISION_WORKFLOW_URL = "http://127.0.0.1:$($env:CUEVISION_PORT)"
git apply --check benchmarks/workspace-baseline.patch
git apply benchmarks/workspace-baseline.patch
docker compose up --build --wait
node benchmarks/workspace.mjs benchmarks/before-rerun.local.json
git apply -R benchmarks/workspace-baseline.patch
docker compose up --build --wait
node benchmarks/workspace.mjs benchmarks/after-rerun.local.json
node benchmarks/compare.mjs benchmarks/before-rerun.local.json benchmarks/after-rerun.local.json
docker compose down
```

The comparison verifies the runner environment, fixture digests and schedule, and asserts that the recommendation and image dimensions match per capture. Keep other traffic off the benchmark stack while gathering samples.

## Workload

Each run has a sequential case with six warmups and a four-client concurrent case with twelve warmups. Each case measures 36 captures, evenly divided among these inputs.

| Input | Workspace action | Generation |
| --- | --- | --- |
| Included table JPEG | Capture sample | Repository fixture verified against the deployed shutter sample |
| Smaller table JPEG | Upload photo | Same source photograph, scaled to 75%, encoded at JPEG quality 0.85 |
| Larger table JPEG | Upload photo | Same source photograph, scaled to 150%, encoded at JPEG quality 0.92 |
| Synthetic table PNG | Upload photo | Canvas-drawn overhead felt and rails, with three differently positioned balls |

Chrome generates the transformed images before measurement. Each capture starts from a fresh page with a new backend session on a warm service stack. Each batch launches after navigation and file selection. In the concurrent case, four independent Chrome instances start together, and the next batch waits for all four. Independent instances avoid throttling rendering in background tabs. Throughput is successful captures divided by the sum of measured batch wall times, excluding setup between batches.

## Measurement

The in-page monotonic clock starts at the capture button's click event. Click-to-advice ends after the displayed recommendation receives a browser rendering opportunity. Click-to-previews ends after both previews decode and have a rendering opportunity. Resource timings record upload, session creation, job status reads, sample retrieval and overlay delivery. PostgreSQL timestamps provide independent queue and worker spans. The stage medians and P95s are not additive. P95 uses nearest rank.

The speech stub records the application's dispatch call and verifies its text matches the visible advice. Its timing excludes native synthesis and audible playback. This workload covers local, warm captures with four inputs. It does not measure real wearable latency, continuous maximum throughput, or resilience under injected outages. Recovery behavior is covered separately by the backend integration tests.

## Observed comparison

Both runs used the same Windows host, local Docker Compose stack, Chrome 158, and Node 22.14.0 on November 26, 2026. Each completed all 72 measured captures. The comparison verified identical fixtures, workload and visible outcomes. [Before measurements](workspace-before.json) · [After measurements](workspace-after.json)

| Metric | Sequential before → after | Four clients before → after |
| --- | ---: | ---: |
| Click to advice, median | 563.80 → 163.05 ms | 563.60 → 164.05 ms |
| Click to advice, P95 | 1,067.90 → 180.50 ms | 1,094.10 → 294.80 ms |
| Click to previews, median | 580.70 → 180.10 ms | 595.25 → 194.80 ms |
| Click to previews, P95 | 1,097.40 → 197.30 ms | 1,126.90 → 312.50 ms |
| Click to speech dispatch, median | 552.65 → 153.05 ms | 563.00 → 164.10 ms |
| Click to speech dispatch, P95 | 1,060.60 → 174.50 ms | 1,100.90 → 281.80 ms |
| Queued, median | 238.50 → 3.00 ms | 341.50 → 52.50 ms |
| Worker, median | 30.00 → 29.00 ms | 30.50 → 31.00 ms |
| Successful captures per second | 1.51 → 4.37 | 5.23 → 14.71 |
| Status GETs per capture, median / P95 | 2 / 3 → 2 / 2 | 2 / 3 → 2 / 3 |

Click-to-advice median improved by 71.1% sequentially and 70.9% with four clients. The optimized sequential and four-client P95 values were both under the 1.5-second target in this configuration. The baseline was also already under that target for this workload.

The baseline spent substantially more time waiting in queue than in the worker. PostgreSQL notifications now wake the relay on new jobs, and the workspace checks recently submitted jobs sooner. The measured worker medians stayed near 30 ms. The faster initial status checks did not increase median requests per capture in this workload, though the shorter interval can send more requests during a slow job.
