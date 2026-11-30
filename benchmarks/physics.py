"""Compare both planners on the same decoded images without the job stack."""

import argparse
from collections import Counter
from datetime import datetime, timezone
from hashlib import sha256
import json
from math import ceil
import os
from pathlib import Path
import platform
from statistics import median
from time import perf_counter_ns, process_time_ns

import cv2 as cv
import numpy as np

from pool_ai_full.analyze import analyze_pool_image


ROOT = Path(__file__).resolve().parents[1]
MODES = ("geometry", "physics")


def synthetic_table(balls):
    image = np.full((540, 1060, 3), (23, 38, 66), dtype=np.uint8)
    image[20:520, 20:1040] = (47, 115, 22)
    for x, y, color in balls:
        cv.circle(image, (x, y), 18, color, thickness=-1, lineType=cv.LINE_8)
    return image


def fixtures():
    sample = ROOT / "sample_pool_table1.jpg"
    photo = cv.imread(str(sample))
    if photo is None:
        raise ValueError(f"Could not read {sample.name}")

    cue = (255, 255, 255)
    yellow = (5, 211, 255)
    red = (79, 79, 240)
    return (
        (sample.name, photo, {"kind": "photo", "encoded_sha256": sha256(sample.read_bytes()).hexdigest()}),
        ("straight", synthetic_table(((530, 350, cue), (530, 193, yellow))), {"kind": "synthetic"}),
        ("cut_and_spare", synthetic_table(((800, 370, cue), (640, 230, yellow), (420, 360, red))),
         {"kind": "synthetic"}),
        ("obstructed", synthetic_table(((530, 410, cue), (530, 170, yellow), (530, 285, red))),
         {"kind": "synthetic"}),
        ("cushion_overlap", synthetic_table(((530, 350, cue), (1028, 193, yellow))), {"kind": "synthetic"}),
    )


def analyze(image, mode):
    wall = perf_counter_ns()
    cpu = process_time_ns()
    result = analyze_pool_image(image, planner=mode)
    cpu_ms = (process_time_ns() - cpu) / 1_000_000
    wall_ms = (perf_counter_ns() - wall) / 1_000_000
    simulation = result.get("simulation")
    best = result["best"]
    if mode == "physics" and simulation is None:
        raise ValueError("Physics analysis did not report a simulation outcome.")

    return {
        "wall_ms": round(wall_ms, 4),
        "cpu_ms": round(cpu_ms, 4),
        "outcome": result["outcome"],
        "detected_balls": result["num_balls"],
        "rectified": result["rectified"],
        "object_idx": int(best["object_idx"]) if best else None,
        "pocket": list(map(float, best["pocket"])) if best else None,
        "simulation": {
            "status": simulation["status"],
            "reason": simulation["reason"],
            "candidates": simulation["candidates"],
            "rollouts": simulation["rollouts"],
            "cue_path_points": len(simulation["cue_path"]),
            "object_path_points": len(simulation["object_path"]),
        } if simulation else None,
    }


def stats(values):
    ordered = sorted(values)
    if not ordered:
        return None
    return {
        "median": round(median(ordered), 3),
        "p95": round(ordered[ceil(0.95 * len(ordered)) - 1], 3),
    }


def summarize(rows):
    complete = [row for row in rows if "error" not in row]
    simulation = [row["simulation"] for row in complete if row["simulation"]]
    return {
        "completed": len(complete),
        "failures": len(rows) - len(complete),
        "wall_ms": stats(row["wall_ms"] for row in complete),
        "cpu_ms": stats(row["cpu_ms"] for row in complete),
        "outcomes": dict(Counter(row["outcome"] for row in complete)),
        "simulation_statuses": dict(Counter(run["status"] for run in simulation)),
        "fallback_reasons": dict(Counter(run["reason"] for run in simulation if run["status"] == "fallback")),
        "candidates": stats(run["candidates"] for run in simulation),
        "rollouts": stats(run["rollouts"] for run in simulation),
    }


def run_benchmark(args):
    cv.setNumThreads(args.opencv_threads)
    inputs = fixtures()
    samples = []
    for iteration in range(-args.warmups, args.iterations):
        for fixture_index, (name, image, _) in enumerate(inputs):
            order = MODES if (iteration + fixture_index) % 2 == 0 else reversed(MODES)
            for mode in order:
                try:
                    result = analyze(image, mode)
                except Exception as exc:
                    if iteration < 0:
                        raise RuntimeError(f"Warmup failed for {name} using {mode}") from exc
                    result = {"error": f"{type(exc).__name__}: {exc}"}
                if iteration >= 0:
                    samples.append({"fixture": name, "planner": mode, "iteration": iteration + 1, **result})

    return {
        "recorded_at": datetime.now(timezone.utc).isoformat(),
        "environment": {
            "platform": platform.platform(),
            "processor": platform.processor(),
            "logical_cpus": os.cpu_count(),
            "python": platform.python_version(),
            "opencv": cv.__version__,
            "opencv_threads": cv.getNumThreads(),
            "numpy": np.__version__,
        },
        "method": {
            "warmups_per_fixture_per_planner": args.warmups,
            "samples_per_fixture_per_planner": args.iterations,
            "concurrency": 1,
            "order": "Each fixture appears in both modes. Planner order alternates by fixture and iteration.",
            "boundary": "Decoded image through detection, planning and overlay drawing. Excludes JPEG decoding, HTTP, queue and PNG encoding.",
            "limits": "One photograph and four synthetic stills. Compares model outcomes and timing. Includes no recorded trajectories or physical calibration data.",
        },
        "fixtures": [
            {"name": name, "width": image.shape[1], "height": image.shape[0],
             "bgr_sha256": sha256(image.tobytes()).hexdigest(), **metadata}
            for name, image, metadata in inputs
        ],
        "summary": {mode: summarize([row for row in samples if row["planner"] == mode]) for mode in MODES},
        "per_fixture": {
            name: {
                mode: summarize([row for row in samples if row["fixture"] == name and row["planner"] == mode])
                for mode in MODES
            }
            for name, _, _ in inputs
        },
        "samples": samples,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", nargs="?", type=Path, default=ROOT / "benchmarks" / "physics.local.json")
    parser.add_argument("--iterations", type=int, default=12)
    parser.add_argument("--warmups", type=int, default=3)
    parser.add_argument("--opencv-threads", type=int, default=1)
    args = parser.parse_args()
    if args.iterations < 1 or args.warmups < 0 or args.opencv_threads < 1:
        parser.error("iterations and OpenCV threads must be positive and warmups must be nonnegative")
    report = run_benchmark(args)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(report["summary"], indent=2))
    return int(any(mode["failures"] for mode in report["summary"].values()))


if __name__ == "__main__":
    raise SystemExit(main())
