# CueVision

CueVision turns a pool-table photo into a shot recommendation you can see and hear. It was conceived for Ray-Ban Meta smart glasses. The browser demo runs without glasses using a simulated capture, an uploaded image, or prerecorded frames.

![CueVision captures a sample photo, shows the annotated result, and opens the corresponding engineering job](docs/media/demo.gif)

Silent walkthrough recorded against the running local stack. [Workspace screenshot](docs/media/workspace.png) · [Engineering screenshot](docs/media/engineering.png)

## The shot workflow

1. Capture or upload a photo with the full table in view.
2. CueVision reconstructs a top-down view, locates the balls, and checks direct paths to the pockets.
3. The companion workspace pairs spoken advice with the original image and an overlay showing the target ball, aim point, and intended pocket.

If the table is unclear or there's no viable direct pot, CueVision explains why. The CPU-based planner uses OpenCV and ghost-ball geometry.

## Run the sample locally

With Docker and Docker Compose, run this from the repository root.

```sh
docker compose up --build --wait
```

Open `http://127.0.0.1:8081`, click **Capture sample**, then **Play advice**. Use **Engineering** to inspect the jobs, queue depth, worker health, and request timings behind the result. See the [dashboard guide](docs/dashboard.md), [API walkthrough](docs/backend.md#submit-a-sample), or [Python CLI guide](pool_ai_full/README.md#cli).

## How it works

```mermaid
flowchart LR
    Capture[Photo capture or upload] --> API[TypeScript API]
    API --> Postgres[(PostgreSQL jobs and results)]
    Postgres --> Relay[Dispatch relay]
    Relay --> Redis[(Redis Streams)]
    Redis --> Worker[TypeScript worker]
    Worker --> Vision[FastAPI and OpenCV]
    Worker --> Postgres
    API --- Images[(Image volume)]
    Worker --- Images
```

PostgreSQL keeps job state durable, Redis Streams distributes jobs to workers, and a shared volume holds originals and overlays. Session-scoped idempotency makes upload retries safe. Worker leases recover interrupted jobs and prevent an expired worker from overwriting a newer result.

## Performance and checks

On a warm local Compose stack, median time from capture to visible advice fell from **564 ms to 164 ms** with four concurrent Chrome clients. The optimized P95 was **295 ms**. The before and after runs used the same four-image fixture mix and preserved the recommendations and image dimensions. [Benchmark method and raw results](benchmarks/workspace.md)

The test suite covers image validation, job recovery, browser playback calls, and stale responses. See the [verification guide](docs/grading.md) and [backend checks](docs/backend.md#development-and-tests).

## Scope and credits

CueVision estimates direct potting shots from a still image. Enable **Simulate shot physics** to preview predicted ball paths with the bounded 2D model. Results depend on table visibility and ball detection quality. The Compose demo is intended for loopback use. Native wearable capture and audio routing remain unverified. [Physics model and limits](docs/physics.md) · [Wearable notes](docs/capture.md#official-meta-wearable-path)

Kylan Thurairajah and `tanishboiiii` created CueVision. `tanishboiiii` contributed the original OpenCV analysis, shot planner, and sample photo. CueVision 2.0 preserves that engine and adds the job pipeline, browser capture, and companion workspace. Kylan's [original Messenger integration](legacy/messenger/) is preserved in the archive.

<details>
<summary>Original README</summary>

ALEX RAYBRAND!!!

</details>
