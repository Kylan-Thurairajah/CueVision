from math import acos, degrees, dist
from statistics import median

import numpy as np

from .physics import TableProfile, simulate_shot
from .planning import shot_candidates
from .vision import TOPDOWN_H, TOPDOWN_W, table_pockets

MAX_CANDIDATES = 3
TRIAL_SPEEDS = (480, 660, 840)
MAX_PATH_POINTS = 256


def simulation_status(status, reason=None, *, speed=None, aim_point=None, cue_path=(), object_path=(),
                      candidates=0, rollouts=0):
    return {
        "status": status,
        "reason": reason,
        "speed": speed,
        "aim_point": aim_point,
        "cue_path": cue_path,
        "object_path": object_path,
        "candidates": candidates,
        "rollouts": rollouts,
    }


def _calibrate(balls):
    if not 2 <= len(balls) <= 16:
        raise ValueError("Simulation needs a reliable layout of 2 to 16 detected balls.")
    measurements = np.asarray(balls, dtype=float)
    if not np.isfinite(measurements).all():
        raise ValueError("The detected ball positions or sizes are invalid.")
    radii = measurements[:, 2]
    radius = float(median(radii))
    if not 8 <= radius <= 30 or any(not 0.7 <= r / radius <= 1.3 for r in radii):
        raise ValueError("The detected ball sizes disagree with the table profile.")
    profile = TableProfile(
        width=TOPDOWN_W - 1, height=TOPDOWN_H - 1, radius=radius,
        pockets=tuple(map(tuple, table_pockets(radius).astype(float))), pocket_radius=0.85 * radius,
    )
    centers = tuple(map(tuple, measurements[:, :2]))
    for index, (x, y) in enumerate(centers):
        if not radius <= x <= profile.width - radius or not radius <= y <= profile.height - radius:
            raise ValueError("A detected ball overlaps a cushion in the table profile.")
        if any(dist((x, y), pocket) <= profile.pocket_radius for pocket in profile.pockets):
            raise ValueError("A detected ball overlaps a pocket opening.")
        if any(dist((x, y), other) < 2 * radius - 1e-7 for other in centers[:index]):
            raise ValueError("Detected ball positions overlap in the table profile.")
    return profile, centers


def _sample_path(path):
    if len(path) <= MAX_PATH_POINTS:
        return path
    indices = np.linspace(0, len(path) - 1, MAX_PATH_POINTS, dtype=int)
    return tuple(path[index] for index in indices)


def plan_physics_shot(balls, cue_idx):
    try:
        profile, centers = _calibrate(balls)
    except ValueError as exc:
        return None, simulation_status("fallback", str(exc))

    cue = np.asarray(centers[cue_idx])
    ranked = sorted(shot_candidates(balls, cue_idx, lateral_offsets=(0,)),
                    key=lambda candidate: candidate["score"], reverse=True)
    candidates = ranked[:MAX_CANDIDATES]
    best = None
    incomplete = False
    rollouts = 0
    for candidate in candidates:
        obj_idx = candidate["object_idx"]
        pocket_idx = min(range(len(profile.pockets)), key=lambda i: dist(candidate["pocket"], profile.pockets[i]))
        target = np.asarray(centers[obj_idx])
        target_direction = np.asarray(profile.pockets[pocket_idx]) - target
        target_direction /= np.linalg.norm(target_direction)
        aim = target - 2 * profile.radius * target_direction
        if not (profile.radius <= aim[0] <= profile.width - profile.radius
                and profile.radius <= aim[1] <= profile.height - profile.radius):
            continue
        collision = tuple(sorted((cue_idx, obj_idx)))

        def trial(point, speed):
            nonlocal incomplete, rollouts
            delta = point - cue
            length = np.linalg.norm(delta)
            if length < 1e-9:
                return None
            rollouts += 1
            playback = simulate_shot(profile, centers, cue_idx, tuple(delta * (speed / length)))
            if not playback.settled:
                incomplete = True
                return None
            if playback.pocketed == ((obj_idx, pocket_idx),) and playback.contacts == (collision,):
                return playback
            return None

        viable = [(speed, result) for speed in TRIAL_SPEEDS if (result := trial(aim, speed)) is not None]
        if not viable:
            continue
        speed, result = viable[len(viable) // 2]
        offset = 0.1 * profile.radius * np.array([-target_direction[1], target_direction[0]])
        aim_tolerance = sum(trial(aim + offset * sign, speed) is not None for sign in (-1, 1))
        rank = (aim_tolerance, len(viable), candidate["score"], -speed)
        if best is not None and rank <= best[0]:
            continue
        delta = aim - cue
        cosine = float(np.clip(np.dot(delta / np.linalg.norm(delta), target_direction), -1, 1))
        shot = {**candidate, "ghost": aim, "pocket": profile.pockets[pocket_idx], "cut_deg": degrees(acos(cosine))}
        best = rank, shot, simulation_status(
            "simulated", speed=speed, aim_point=tuple(aim),
            cue_path=_sample_path(result.paths[cue_idx]), object_path=_sample_path(result.paths[obj_idx]),
        )

    if best is not None:
        return best[1], {**best[2], "candidates": len(candidates), "rollouts": rollouts}
    work = {"candidates": len(candidates), "rollouts": rollouts}
    if incomplete:
        return None, simulation_status("fallback", "Simulation reached its time or collision limit.", **work)
    return None, simulation_status(
        "no_clear_pot", "No tested direct shot reached its pocket without a scratch or extra contact.", **work,
    )
