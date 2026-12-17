import math
from types import SimpleNamespace

import numpy as np
import pytest

from contracts import RiskMonitor, clock, contact, forecast_covariance, validate_frame

BOX = [4.0, 2.0, 1.6]
FORWARD = -math.pi / 2


def event(i):
    pose = np.eye(4)
    pose[2, 3] = float(i)
    return dict(frame=i, t=i / 10, pose=pose.tolist())


def target():
    return dict(
        id=1,
        status="confirmed",
        x=[0.0, 0.0, 15.25, 0.0, 0.0, 0.0],
        yaw=FORWARD,
        dimensions=BOX,
        support=[],
        covariance=np.eye(6).tolist(),
        forecast={str(i / 10): [0.0, 0.0, 15.25] for i in range(1, 21)},
    )


def test_clock():
    assert clock(2, 0.2, 0.2, 0.2, 1) == "available"
    assert clock(2, 0.2, 0.2, 0.2, 2) == "duplicate"
    assert clock(1, 0.1, 0.2, 0.2, 2) == "out_of_order"
    assert clock(2, 0.2, 0.3, 0.2, 1) == "not_received"
    assert clock(2, 0.2, 0.3, 0.3, 1) == "stale"
    with pytest.raises(ValueError):
        clock(2, 0.2, 0.1, 0.2)


def test_5_hz_and_packet_loss():
    # lidar frames 0, 2, 6. No packet at tick 4. Never recycle a stale frame.
    available = []
    for k in range(7):
        latest = max(i for i in [0, 2, 6] if i <= k)
        available.append(clock(latest, latest / 10, latest / 10, k / 10) == "available")
    assert available == [True, False, True, False, False, False, True]


@pytest.mark.parametrize(
    "point,speed,expected",
    [
        ((0, 14.25), (0, -5), 2.0),
        ((0, 14.26), (0, -5), None),
        ((0, 4.25), (0, 0), 0.0),
        ((0, 5), (0, 0), None),
        ((0, 5), (0, 1), None),
        ((2, 10), (0, -10), None),
        ((3.9, 2), (-2, 0), 1.0),
        ((3.9, 10), (-2, -20), None),
    ],
)
def test_swept_boxes(point, speed, expected):
    value = contact(point, speed, BOX, FORWARD)
    if expected is None:
        assert value is None
    else:
        assert value == pytest.approx(expected)


def test_yaw():
    assert contact([0, 5.25], [0, -1], BOX, 0) == pytest.approx(2)
    assert contact([0, 5.25], [0, -1], BOX, FORWARD) == pytest.approx(1)
    with pytest.raises(ValueError):
        contact([0, 0], [0, 1], [4, 0, 2], 0)


def test_covariance():
    rng = np.random.default_rng(54)
    b = rng.normal(size=(6, 6))
    p = b @ b.T
    tr = dict(covariance=p.tolist())
    f = np.eye(6)
    f[:3, 3:] = 0.1 * np.eye(3)
    g = np.vstack([0.005 * np.eye(3), 0.1 * np.eye(3)])
    for i in range(1, 21):
        p = f @ p @ f.T + g @ np.diag([9.0, 9.0, 1.0]) @ g.T + np.eye(6) * 1e-7
        np.testing.assert_allclose(forecast_covariance(tr, i), p[:3, :3], rtol=1e-12, atol=1e-12)
    with pytest.raises(ValueError):
        forecast_covariance(tr, 21)


def test_ego_and_missing():
    monitor = RiskMonitor()
    assert monitor.step(event(0), [])["reason"] == "no_previous_pose"
    with pytest.raises(ValueError):
        monitor.step(event(2), [])
    risk = monitor.step(event(1), [target()])
    assert risk["ttc_s"] == pytest.approx(1)
    assert risk["relative_xz_mps"] == [0, -10]
    assert monitor.step(event(2), [])["reason"] == "no_visible_tracks"
    tr = target()
    tr["forecast"] = {}
    assert monitor.step(event(3), [tr])["reason"] == "invalid_forecast"


def test_schema():
    row = event(0)
    cal = SimpleNamespace(digest="00" * 32, left=np.eye(3, 4), right=np.eye(3, 4))
    result = dict(**row, tracks=[target()], groups=[], input=dict(camera_count=0, lidar_indices=[]))
    validate_frame(row, result, [], cal)
    result["tracks"][0]["covariance"][0][0] = -1.0
    with pytest.raises(ValueError, match="covariance"):
        validate_frame(row, result, [], cal)
    result["tracks"] = [target(), target()]
    with pytest.raises(ValueError, match="duplicate"):
        validate_frame(row, result, [], cal)
