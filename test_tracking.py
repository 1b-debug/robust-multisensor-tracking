"""Analytic fixtures, no dataset or pretrained weights required."""

from dataclasses import asdict, replace
import itertools
import json
import numpy as np
import pytest

from geometry import Calibration, angle, project, transform, ego_pose
from observation_cache import load_or_build, time_mask, windows
from sensors import Observation
from study import select, replay
from fusion import Fusion, assign, pair, visible_tracks


def calibration():
    p = np.array([[400.0, 0.0, 320.0, 0.0], [0.0, 400.0, 160.0, 0.0], [0.0, 0.0, 1.0, 0.0]])
    q = p.copy()
    q[0, 3] = -216.0
    return Calibration(p, q, np.eye(4), np.eye(4), "synthetic")


def test_stereo_analytic_and_projection_boundaries():
    c = calibration()
    xyz = np.array([[2.0, 1.0, 20.0], [0.0, 0.0, -2.0], [0.0, 0.0, 1e-8], [0.0, 1.7, 10.0]])
    a, valid = project(c.left, xyz)
    b, _ = project(c.right, xyz)
    assert valid.tolist() == [True, False, False, True]
    assert np.isnan(a[1:3]).all()
    np.testing.assert_allclose(a[[0, 3]], [[360, 180], [320, 228]])
    for i in (0, 3):
        np.testing.assert_allclose(c.triangulate(a[i], a[i, 0] - b[i, 0]), xyz[i], atol=1e-10)
    with pytest.raises(ValueError):
        c.triangulate(a[0], 0)
    assert angle(np.pi + 0.2) == pytest.approx(-np.pi + 0.2)


def test_pose_chain():
    origin = np.zeros(6)
    row = np.array([0.0, np.rad2deg(3 / 6378137), 0.0, 0.0, 0.0, np.pi / 2])
    pose = ego_pose(row, origin)
    np.testing.assert_allclose(transform(pose, np.array([1.0, 0.0, 0.0])), [3, 1, 0], atol=1e-12)
    np.testing.assert_allclose(np.linalg.inv(pose) @ pose, np.eye(4), atol=1e-12)


def test_assignment_against_exhaustive():
    rng = np.random.default_rng(71)
    for n, m in itertools.product(range(1, 5), repeat=2):
        for _ in range(10):
            a = rng.uniform(0, 2, (n, m))
            a[a > 1.7] = np.inf
            choices = []
            for cols in itertools.product(range(-1, m), repeat=n):
                used = [j for j in cols if j >= 0]
                if len(set(used)) != len(used):
                    continue
                items = [a[i, j] for i, j in enumerate(cols) if j >= 0]
                if all(v <= 1 for v in items):
                    choices.append((-len(items), sum(items)))
            got = assign(a, 1.0)
            assert (-len(got), sum(a[i, j] for i, j in got)) == pytest.approx(min(choices))
    assert assign(np.empty((3, 0)), 1.0) == []


def sample(sensor="camera", x=0.0):
    return Observation(
        sensor,
        "Car",
        [x, 0.0, 20.0],
        [4.0, 2.0, 1.5],
        0.0,
        0.9,
        0.8,
        [270.0, 130.0, 370.0, 190.0],
        10,
    )


def frame(i):
    camera = {"shape": [320, 640, 3], "observations": [asdict(sample())]}
    laser = {"observations": [asdict(sample("lidar"))], "scores": {"pointnet-v1-s17": [0.3]}}
    return dict(
        frame=i, t=i / 10, pose=np.eye(4).tolist(), camera={"1.0": camera}, lidar={"1.0": laser}
    )


def test_pair_class_and_sensor_isolation():
    a, b = sample(), sample("lidar")
    assert pair([a, b], "F") == [[1, 0]]
    assert pair([a, b], "V") == [[0]]
    assert pair([a, b], "L") == [[1]]
    assert pair([a, replace(b, category="Pedestrian")], "F") == [[0], [1]]
    r = frame(0)
    assert select(r, "both20", True, "F")[0] == []
    assert select(r, "clean", False, "QP17")[0][1].quality == 0.3
    assert len(select(r, "clean", False, "screen17")[0]) == 1
    assert select(r, "clean", False, "QI")[0][1].quality == 0.8


def test_recovery_and_causality():
    c = calibration()
    rows = [frame(i) for i in range(52)]

    def play(mode):
        return [r for r, _ in replay(rows, c, mode, "both20", "numpy")]

    short, long = play("F"), play("F24")
    assert short[:20] == long[:20]
    assert short[19]["visible"][0]["id"] == long[40]["visible"][0]["id"] == 1
    assert short[41]["visible"][0]["id"] == 2
    assert not any(r["visible"] for r in long[20:40])
    rows[50]["camera"]["1.0"]["observations"] = []
    assert play("F")[:50] == short[:50]
    rows[10]["t"] = 0.8
    with pytest.raises(ValueError):
        play("F")


def test_pose_compensated_stationary_and_psd():
    tr = Fusion("QI", paired_birth=True)
    for i in range(24):
        pose = np.eye(4)
        pose[0, 3] = i * 0.1
        r = tr.step(i, i / 10, pose, [sample(s, -i * 0.1) for s in ("camera", "lidar")])
        t = r["tracks"][0]
        np.testing.assert_allclose(t["x"], [0, 0, 20, 0, 0, 0], atol=1e-10)
        assert np.linalg.eigvalsh(t["covariance"]).min() > 0
        if i:
            assert len(t["support"]) == len(set(t["support"])) == 2
            assert all(0.5 <= u["scale"] <= 8 for u in r["updates"])
    with pytest.raises(ValueError):
        tr.step(24, 2.4, np.zeros((4, 4)), [])
    with pytest.raises(ValueError):
        tr.step(24, 2.3, np.eye(4), [])
    assert tr.frame == 23
    r["tracks"][0]["center"] = [-15.5, 0.0, 20.0]
    box = visible_tracks(r, calibration().left, [320, 640])[0]["bbox"]
    assert box[0] == 0 and box[2] > 0


def test_verified_restart_and_invalidation(tmp_path):
    p = tmp_path / "one.json"
    key = {"source": "v1"}
    saved = load_or_build(p, key, lambda: {"value": 1})
    assert load_or_build(p, key, lambda: pytest.fail("rebuilt")) == saved
    with pytest.raises(ValueError):
        load_or_build(p, {"source": "v2"}, lambda: {})
    saved["payload"]["value"] = 2
    p.write_text(json.dumps(saved))
    with pytest.raises(ValueError):
        load_or_build(p, key, lambda: {})


def test_common_start_then_adapt():
    rows = [frame(i) for i in range(3)]
    traces = [
        [r for r, _ in replay(rows, calibration(), m, "clean", "numpy")]
        for m in ("F", "Q", "I", "QI")
    ]
    assert all(t[0] == traces[0][0] for t in traces)
    assert traces[0][1]["tracks"][0]["covariance"] != traces[1][1]["tracks"][0]["covariance"]


def test_common_masks():
    x = time_mask("0014", 9, 5000, "lidar", 731)
    y = time_mask("0014", 9, 5000, "lidar", 731)
    assert np.array_equal(x, y) and np.all((x >= 0.25) | (y < 0.5))
    assert not np.array_equal(x, time_mask("0014", 10, 5000, "lidar", 731))
    assert windows(50, 20) == [(20, 40)] and not windows(49, 20)
