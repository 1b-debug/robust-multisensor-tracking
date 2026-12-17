"""Causal 10 Hz frame contract. Coordinates and units are documented in README.md."""

from __future__ import annotations

import math
from collections.abc import Sequence
import numpy as np

SCHEMA = "kitti-risk/1"


def _array(value, shape: tuple) -> np.ndarray:
    a = np.asarray(value, dtype=float)
    if a.shape != shape or not np.isfinite(a).all():
        raise ValueError(f"expected finite {shape}")
    return a


def clock(frame: int, acquired: float, received: float, cutoff: float, previous: int = -1) -> str:
    """Classify a packet against one consumption deadline without looking ahead."""
    if (
        type(frame) is not int
        or frame < 0
        or not all(map(math.isfinite, (acquired, received, cutoff)))
    ):
        raise ValueError("invalid packet")
    if received < acquired or abs(acquired - frame / 10) > 1e-8:
        raise ValueError("invalid timestamp")
    if frame <= previous:
        return "duplicate" if frame == previous else "out_of_order"
    if received > cutoff:
        return "not_received"
    if cutoff - acquired > 0.05:
        return "stale"
    return "available"


def forecast_covariance(track: dict, steps: int) -> np.ndarray:
    """World-frame position covariance after 1..20 prediction ticks, without updates."""
    if type(steps) is not int or not 1 <= steps <= 20:
        raise ValueError("horizon outside 0.1..2.0 s")
    p = _array(track["covariance"], (6, 6))
    dt = 0.1
    h = np.column_stack((np.eye(3), np.eye(3) * steps * dt))
    # An acceleration i ticks before the endpoint contributes dt² (i+1/2).
    a = dt**4 * steps * (4 * steps**2 - 1) / 12
    jitter = 1e-7 * (steps + dt**2 * steps * (steps - 1) * (2 * steps - 1) / 6)
    return h @ p @ h.T + np.diag([9 * a, 9 * a, a]) + np.eye(3) * jitter


def contact(center: Sequence, velocity: Sequence, dimensions: Sequence, yaw: float) -> float | None:
    """First 2-D footprint contact in [0,2] by continuous separating-axis tests."""
    x, z = center
    vx, vz = velocity
    length, width, height = dimensions
    if min(dimensions) <= 0 or not all(
        map(math.isfinite, (x, z, vx, vz, length, width, height, yaw))
    ):
        raise ValueError("invalid footprint")
    c, s = math.cos(yaw), math.sin(yaw)
    begin, end = 0.0, 2.0
    for a, b in ((1.0, 0.0), (0.0, 1.0), (c, -s), (s, c)):
        radius = (
            0.9 * abs(a)
            + 2.25 * abs(b)
            + (length * abs(a * c - b * s) + width * abs(a * s + b * c)) / 2
        )
        offset, speed = a * x + b * z, a * vx + b * vz
        if abs(speed) < 1e-9:
            if abs(offset) > radius + 1e-9:
                return None
            continue
        t1, t2 = (-radius - offset) / speed, (radius - offset) / speed
        begin = max(begin, min(t1, t2))
        end = min(end, max(t1, t2))
        if begin > end + 1e-9:
            return None
    return min(2.0, begin)


class RiskMonitor:
    """Reset at each sequence. Calls are transactional for invalid pose or clock."""

    def __init__(self):
        self.previous = None
        self.frame = -1

    def step(self, result: dict, visible: list[dict]) -> dict:
        frame = result["frame"]
        t = result["t"]
        if frame != self.frame + 1 or clock(frame, t, t, t, self.frame) != "available":
            raise ValueError("nonconsecutive replay")
        pose = _array(result["pose"], (4, 4))
        rotation = pose[:3, :3]
        if (
            not np.allclose(pose[3], [0, 0, 0, 1])
            or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-5)
            or np.linalg.det(rotation) < 0
        ):
            raise ValueError("invalid ego pose")
        origin = pose[:3, 3]
        risk = dict(
            schema=SCHEMA,
            ttc_s=None,
            id=None,
            relative_xz_mps=None,
            reason=None,
            invalid=0,
            ego_world_mps=None,
            sigma_xz_1s_m=None,
        )
        if self.previous is None:
            risk["reason"] = "no_previous_pose"
        else:
            ego = (origin - self.previous) * 10
            risk["ego_world_mps"] = ego.tolist()
            best = None
            for tr in visible:
                try:
                    state = _array(tr["x"], (6,))
                    pred = _array(tr["forecast"]["1.0"], (3,))
                    if tr["status"] != "confirmed" or not np.allclose(
                        pred, state[:3] + state[3:], rtol=0, atol=1e-7
                    ):
                        raise ValueError("forecast disagrees with state")
                    velocity = (pred - state[:3] - ego) @ rotation
                    center = (state[:3] - origin) @ rotation
                    xz = [float(velocity[0]), float(velocity[2])]
                    hit = contact((center[0], center[2]), xz, tr["dimensions"], tr["yaw"])
                    if hit is None or (best is not None and (hit, tr["id"]) >= best):
                        continue
                    covariance = rotation.T @ forecast_covariance(tr, 10) @ rotation
                    sigmas = [math.sqrt(covariance[k, k]) for k in (0, 2)]
                except (KeyError, TypeError, ValueError):
                    risk["invalid"] += 1
                    continue
                best = hit, tr["id"]
                risk.update(ttc_s=hit, id=tr["id"], relative_xz_mps=xz, sigma_xz_1s_m=sigmas)
            if best is None:
                risk["reason"] = (
                    "no_visible_tracks"
                    if not visible
                    else "invalid_forecast"
                    if risk["invalid"]
                    else "no_contact_in_horizon"
                )
        self.previous = origin.copy()
        self.frame = frame
        return risk


def validate_frame(row: dict, result: dict, obs: list, cal) -> None:
    """Audit observed packets and their provenance. No label or forecast-target input."""
    frame = row["frame"]
    t = row["t"]
    if (
        clock(frame, t, t, t) != "available"
        or result["frame"] != frame
        or result["t"] != t
        or not np.array_equal(row["pose"], result["pose"])
    ):
        raise ValueError("frame mismatch")
    if len(bytes.fromhex(cal.digest)) != 32:
        raise ValueError("invalid calibration hash")
    for p in (cal.left, cal.right):
        _array(p, (3, 4))
    trace = result["input"]
    n = trace["camera_count"]
    indices = trace["lidar_indices"]
    if (
        n < 0
        or n + len(indices) != len(obs)
        or len(set(indices)) != len(indices)
        or any(i < 0 for i in indices)
    ):
        raise ValueError("invalid observation provenance")
    if n and not all(row["source"][s] for s in ("image_2", "image_3")):
        raise ValueError("stereo source absent")
    if indices and not row["source"]["velodyne"]:
        raise ValueError("LiDAR source absent")
    used = set()
    ids = set()
    for i, o in enumerate(obs):
        _array(o.center, (3,))
        _array(o.bbox, (4,))
        if (
            o.sensor != ("camera" if i < n else "lidar")
            or not 0 <= o.quality <= 1
            or min(_array(o.dimensions, (3,))) <= 0
            or not math.isfinite(o.score + o.yaw)
        ):
            raise ValueError("invalid observation")
    if sorted(k for group in result["groups"] for k in group) != list(range(len(obs))):
        raise ValueError("association partition")
    for tr in result["tracks"]:
        if tr["id"] in ids:
            raise ValueError("duplicate track")
        ids.add(tr["id"])
        p = _array(tr["covariance"], (6, 6))
        if not np.allclose(p, p.T, atol=1e-10) or np.linalg.eigvalsh(p)[0] < -1e-9:
            raise ValueError("invalid covariance")
        state = _array(tr["x"], (6,))
        pred = _array([tr["forecast"][str(i / 10)] for i in range(1, 21)], (20, 3))
        if not np.allclose(
            pred, state[:3] + np.arange(1, 21)[:, None] / 10 * state[3:], rtol=0, atol=1e-7
        ):
            raise ValueError("invalid forecast")
        sensors = set()
        for i in tr["support"]:
            if i in used or not 0 <= i < len(obs) or obs[i].sensor in sensors:
                raise ValueError("invalid or duplicate support")
            used.add(i)
            sensors.add(obs[i].sensor)
