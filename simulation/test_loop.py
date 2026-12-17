"""Analytic geometry, invalid inputs, and control counterfactuals."""

from pathlib import Path
import sys
import numpy as np

for name in ("mot17-kalman-tracker", "robotics-state-estimation", "vehicle-path-tracking"):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / name))
from .loop import Vehicle, actor_at, run, compare, plan, ttc, safety, prediction_scores  # noqa: E402
from .render import relative, camera_pose, visible, box_observations, scan_points, CAL, billboard  # noqa: E402


def test_geometry_and_entry():
    eye = camera_pose(Vehicle(0.0, 0.0, 0.0))
    np.testing.assert_allclose(relative(eye, [20.0, 2.0]), [-2.0, 0.95, 20.0], atol=1e-12)
    assert not visible(relative(eye, actor_at("merge", 0)))
    assert visible(relative(eye, actor_at("merge", 1)))
    assert not visible(np.array([0, 0, 70]))
    assert not visible(np.array([0, 0, -1]))
    assert ttc(10, 0) is None and ttc(5, -1) is None and ttc(6, 3) == 2
    assert safety(Vehicle(0, 0, 0), 5, [5.5, 0, 3])[0] == 0
    assert safety(Vehicle(0, 0, 0), 5, [4, 0, 3])[0] < 0
    assert safety(Vehicle(0, 0, 0), 5, [4, 2, 3])[0] > 0


def test_render():
    center = np.array([0.0, 0.95, 20.0])
    texture = np.full((30, 50, 3), 255, np.uint8)
    left = billboard(texture, center, 0)
    right = billboard(texture, center, 0.54)
    u = np.where(left[:, :, 0] == 255)[1].mean()
    r = np.where(right[:, :, 0] == 255)[1].mean()
    np.testing.assert_allclose(CAL.triangulate(np.array([u, 180]), u - r)[2], 18, atol=0.6)
    scan = scan_points(center, 1, 5)
    np.testing.assert_allclose(scan[:, 0].mean(), 18.0, atol=0.005)
    assert scan.shape[1] == 4


def test_masking():
    center = np.array([0.1, 1, 20])
    obs = box_observations(center, 17, 101, "outage")
    assert all(o.sensor != "lidar" for o in obs)
    assert obs == box_observations(center, 17, 101, "outage")
    assert box_observations(center, 17, 101, "occlusion") == []
    assert box_observations(center, 24, 101, "occlusion")
    assert box_observations(center, 17, 101, "normal") != box_observations(
        center, 17, 102, "normal"
    )
    assert all("id" not in o.__dict__ for o in obs)
    assert plan(Vehicle(0, 0, 0), 10, [])["fallback"]
    invalid = [dict(id=8, x=[10, 0], status="confirmed", forecast={"1.0": [np.nan, 0, 0]})]
    assert plan(Vehicle(0, 0, 0), 10, invalid)["fallback"]


def test_counterfactual():
    def trial(**kwargs):
        return run("brake", "F", "normal", 700, limit=30, **kwargs)

    a = trial()
    b = trial(intervene=16)
    c = trial(intervene=16, disconnected=a)
    assert compare(a, b, 16)["passed"]
    assert not compare(a, c, 16)["passed"]
    assert min(r["applied"] for r in a[16:]) < 0


def test_constant_velocity():
    rows = run("brake", "O", "normal", 701, limit=10)
    scores = prediction_scores(rows, 10)
    np.testing.assert_allclose(scores["ade_cv_hold"], [0, 3.85], atol=1e-10)
    assert scores["fde_cv_hold"] == [0, 7]
    assert rows[-1]["clock"]["integrated_to"] is None
    assert prediction_scores(rows, 20)["used"] == 0
