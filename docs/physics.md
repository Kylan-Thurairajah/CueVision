# Billiards physics

CueVision has an opt-in 2D simulator for direct pots. A still photo supplies estimated ball positions. The simulator tests a bounded set of aim points and launch speeds, then draws its predicted cue-ball and object-ball paths on the overlay.

## Try it

In the analysis workspace, enable **Simulate shot physics** before capturing or uploading a photo. Look for **Simulated shot** and **Predicted ball paths** in a successful result. A **Geometric fallback** displays the existing advice with the reason simulation could not use the layout. **No clear simulated pot** means none of the tested direct shots survived the model's checks.

With the Python dependencies installed, generate a deterministic straight-shot fixture from the repository root and upload it with physics enabled.

```sh
python -c 'import cv2; from benchmarks.physics import fixtures; cv2.imwrite("physics-straight.png", fixtures()[1][1])'
```

```sh
python -m pool_ai_full.cli sample_pool_table1.jpg --planner physics --overlay overlay.png
```

The FastAPI analyzer and the job API accept `planner=physics` as a query parameter. The default is `geometry`. Results keep the existing advice and annotated PNG. Physics results add simulation status, a nullable reason, path samples, and the number of candidates and rollouts. A simulated result also returns an aim point in overlay pixels and an estimated launch speed in overlay pixels per second.

## Model and bounds

- The normalized profile uses the 1024×512 rectified view, the median detected radius, and six estimated pocket centers. The planner rejects overlapping detections, inconsistent radii, and centers outside its playable bounds or inside a pocket.
- The simulator advances at 120 steps per modeled second for up to five seconds per rollout. Swept contact detection covers ball impacts, cushion rebounds, and pocket capture within each step. The model uses equal-mass balls, fixed rolling deceleration, and dissipative restitution.
- Ghost-ball geometry supplies up to three center-aim candidates. The planner tries three speeds and up to two aim offsets per candidate. It favors shots tolerant to aim and speed changes that pot only the target in the intended pocket and avoid extra ball contacts.
- Candidate and event limits cap the work on crowded layouts. Insufficient calibration or inconclusive rollouts can return a geometric fallback. Validated candidates that fail the modeled shot checks produce a no-clear-pot result.

## Verification and calibration

Analytical and synthetic tests cover collision transfer, energy dissipation, cushion rebounds, pocket capture, scratches, blockers, deterministic replay, and invalid inputs. The benchmark measures the geometry and physics paths on the same photographed and synthetic layouts. The reported units and trajectories describe the normalized model.

On the five-fixture workload, both planners completed all 60 runs. Geometry took **12.4 ms median / 14.5 ms P95** and physics took **31.2 ms median / 52.0 ms P95** from decoded image through overlay drawing. Physics produced 24 simulated recommendations, 24 no-clear-pot results, and 12 geometric fallbacks. Run `python -m benchmarks.physics` to repeat the comparison. [Raw results](../benchmarks/physics-results.json)

Recorded shots with known physical table geometry and tracked trajectories are still needed to measure path error, pot agreement, and scratch agreement before enabling the simulator by default. Spin, bank-shot recommendations, and multi-shot planning remain future work.
