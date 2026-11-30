# Companion and engineering dashboards

Start CueVision with `docker compose up --build --wait`. Open `http://127.0.0.1:8081` for the workspace or `http://127.0.0.1:8081/engineering` for the engineering view. The published Compose port binds to loopback.

## Workspace

Capture the included photo, upload a JPEG or PNG, or select multiple named frames for replay. Each accepted capture shows progress and its result. Compare the original photo with the annotated image and select **Play advice** to hear the recommendation if your browser has a speech voice. The playback setting can also read the current recommendation automatically.

Session history reads jobs from the same authenticated API used during capture. The workspace checks an active job every 100 ms for the first 750 ms, then backs off to 500 ms. Polling ends when the job finishes or you choose another capture. Switch between views using the app navigation to keep your active session. Refreshing the page clears the in-memory session credentials. The simpler `/capture` workspace remains available for reproducing the original browser benchmark.

## Engineering

The engineering view reads `GET /engineering/snapshot` periodically. Queue counts come from PostgreSQL job states. Workers publish heartbeats every five seconds and become unavailable when a heartbeat is over 15 seconds old or Redis dispatch is unavailable. Job rows show capture source, state, attempt count, time to first claim, and the latest attempt's processing duration. The capture-source panel shows session totals and the last submission for each source. Request latency summarizes up to 100 recent job and session API responses from the running API process. The latest 20 appear as diagnostic events with route templates, status codes, and durations. Request observations reset when the API restarts and omit image bytes, advice, filenames, and credentials.

The snapshot is for the local stack. Add operator authentication before publishing it on a shared network.

## Verify

1. Open the workspace and capture the sample twice. Open the older result from session history and verify that it shows the corresponding job and images.
2. Open **Engineering**. Check that the completed jobs, their capture source, and a recent worker heartbeat appear. Return to the workspace using the app navigation and check that history is still available.
3. To exercise the unavailable state, temporarily set browser DevTools to **Offline** on the engineering view. Restore the connection and refresh the snapshot.

With Compose running, use the browser test dependency installed by `npm ci` in `apps/backend`. The setup in the [capture guide](capture.md#audio-and-browser-verification) also applies to these checks. Run `npm --prefix apps/backend run test:dashboard` with `CUEVISION_WORKFLOW_URL` set to the stack URL.
