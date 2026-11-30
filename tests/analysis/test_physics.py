import base64
from math import hypot

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from pool_ai_full.detectors import HoughBallDetector
from pool_ai_full.physics import TableProfile, simulate_shot
from pool_ai_full.server import app


def table(**overrides):
    options = {
        "width": 400,
        "height": 200,
        "radius": 5,
        "pockets": (),
        "pocket_radius": 6,
        "rolling_deceleration": 0,
        "cushion_restitution": 1,
        "ball_restitution": 1,
    }
    return TableProfile(**(options | overrides))


def test_head_on_collision_transfers_momentum_and_is_deterministic():
    profile = table()
    centers = ((30, 50), (60, 50))
    first = simulate_shot(profile, centers, 0, (100, 0), max_steps=3, dt=0.1)
    second = simulate_shot(profile, centers, 0, (100, 0), max_steps=3, dt=0.1)

    assert first == second
    assert first.contacts == ((0, 1),)
    assert first.final_velocities[0] == pytest.approx((0, 0))
    assert first.final_velocities[1] == pytest.approx((100, 0))


def test_glancing_collision_preserves_energy_and_changes_both_paths():
    result = simulate_shot(table(), ((25, 40), (60, 46)), 0, (100, 0), max_steps=3, dt=0.1)

    assert result.contacts == ((0, 1),)
    assert result.final_velocities[0] == pytest.approx((36, -48))
    assert result.final_velocities[1] == pytest.approx((64, 48))
    assert sum(hypot(*velocity) ** 2 for velocity in result.final_velocities) == pytest.approx(100 ** 2)


def test_swept_contact_catches_a_ball_crossed_within_one_step():
    result = simulate_shot(table(), ((30, 50), (60, 50)), 0, (600, 0), max_steps=1, dt=0.1)

    assert result.contacts == ((0, 1),)
    assert result.final_velocities[0] == pytest.approx((0, 0))
    assert result.final_velocities[1] == pytest.approx((600, 0))
    assert result.steps == 1
    assert not result.settled


def test_blocking_ball_is_hit_before_the_intended_target():
    result = simulate_shot(table(), ((30, 50), (100, 50), (60, 50)), 0, (100, 0), max_steps=3, dt=0.1)

    assert result.contacts == ((0, 2),)
    assert result.final_velocities[1] == pytest.approx((0, 0))
    assert result.paths[1][-1] == pytest.approx((100, 50))


def test_cushion_reflects_the_normal_velocity_and_loses_energy():
    result = simulate_shot(
        table(cushion_restitution=0.75), ((17, 50),), 0, (-100, 20), max_steps=3, dt=0.1,
    )

    assert result.final_velocities[0] == pytest.approx((75, 20))
    assert min(point[0] for point in result.paths[0]) >= 5 - 1e-6
    assert hypot(*result.final_velocities[0]) < hypot(-100, 20)


def test_pocket_captures_the_object_or_records_a_cue_ball_scratch():
    profile = table(pockets=((10, 50),))
    pot = simulate_shot(profile, ((60, 50), (35, 50)), 0, (-100, 0), max_steps=6, dt=0.1)
    scratch = simulate_shot(profile, ((35, 50),), 0, (-100, 0), max_steps=6, dt=0.1)

    assert pot.pocketed == ((1, 0),)
    assert scratch.pocketed == ((0, 0),)
    assert pot.settled and scratch.settled


def test_rolling_friction_stops_a_ball_without_reversing_it():
    result = simulate_shot(
        table(rolling_deceleration=100), ((50, 50),), 0, (30, 0), max_steps=10, dt=0.1,
    )

    assert result.settled
    assert result.final_velocities[0] == pytest.approx((0, 0))
    assert all(a[0] <= b[0] for a, b in zip(result.paths[0], result.paths[0][1:]))


@pytest.fixture
def client():
    with TestClient(app) as active:
        yield active


def upload_layout(client, monkeypatch, balls, planner):
    def detect(_detector, _warp):
        return balls, 0

    monkeypatch.setattr(HoughBallDetector, "detect", detect)
    image = np.zeros((280, 540, 3), dtype=np.uint8)
    image[12:-12, 12:-12] = (0, 180, 0)
    encoded, png = cv2.imencode(".png", image)
    assert encoded
    response = client.post(
        "/analyze",
        params={"felt": "green", "planner": planner},
        files={"file": ("synthetic.png", png.tobytes(), "image/png")},
    )
    assert response.status_code == 200, response.text
    return response.json()


def test_physics_analysis_returns_sampled_paths_and_annotated_image(client, monkeypatch):
    balls = [(512, 320, 12), (512, 180, 12)]
    result = upload_layout(client, monkeypatch, balls, "physics")
    geometry = upload_layout(client, monkeypatch, balls, "geometry")

    assert result["outcome"] == "recommendation"
    assert result["best"]["object_idx"] == 1
    assert geometry.get("simulation") is None
    simulation = result["simulation"]
    assert simulation["status"] == "simulated"
    assert simulation["reason"] is None
    assert simulation["speed"] > 0
    assert len(simulation["aim_point"]) == 2
    for path, start in ((simulation["cue_path"], [512, 320]), (simulation["object_path"], [512, 180])):
        assert 2 <= len(path) <= 256
        assert path[0] == pytest.approx(start)
        assert all(0 <= x < 1024 and 0 <= y < 512 for x, y in path)

    assert result["overlay_png_base64"] != geometry["overlay_png_base64"]
    overlay = base64.b64decode(result["overlay_png_base64"], validate=True)
    decoded = cv2.imdecode(np.frombuffer(overlay, dtype=np.uint8), cv2.IMREAD_COLOR)
    assert decoded.shape == (512, 1024, 3)


def test_overlapping_detections_fall_back_to_geometric_advice(client, monkeypatch):
    balls = [(512, 320, 12), (512, 180, 12), (523, 180, 12)]
    result = upload_layout(client, monkeypatch, balls, "physics")
    geometry = upload_layout(client, monkeypatch, balls, "geometry")

    assert result["outcome"] == geometry["outcome"]
    assert result["best"] == geometry["best"]
    assert result["advice"] == geometry["advice"]
    assert result["simulation"]["status"] == "fallback"
    assert result["simulation"]["reason"]
    assert not result["simulation"]["cue_path"]
    assert not result["simulation"]["object_path"]


def test_physics_can_rule_out_a_geometric_recommendation(client, monkeypatch):
    balls = [(30, 30, 12), (190, 480, 12)]
    result = upload_layout(client, monkeypatch, balls, "physics")
    geometry = upload_layout(client, monkeypatch, balls, "geometry")

    assert geometry["outcome"] == "recommendation"
    assert result["outcome"] == "no_clear_pot"
    assert result["best"] is None
    assert result["simulation"]["status"] == "no_clear_pot"
    assert result["simulation"]["rollouts"] > 0


def test_analysis_rejects_unknown_planner_mode(client):
    response = client.post(
        "/analyze", params={"planner": "unknown"},
        files={"file": ("invalid.png", b"\x89PNG\r\n\x1a\n", "image/png")},
    )
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "validation_error"
