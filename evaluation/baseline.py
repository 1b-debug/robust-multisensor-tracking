"""Independent implementation of the AB3DMOT paper's tracking core."""

from dataclasses import dataclass
from itertools import product

import numpy as np
from scipy.optimize import linear_sum_assignment

from .overlap import overlaps, validate

H = np.eye(7, 10)
R = np.diag([0.5, 0.3, 0.6, 0.3, 0.25, 0.25, 0.25]) ** 2
SIGNS = np.array(list(product((-1.0, 1.0), repeat=3)))


def measurement(obs: dict) -> np.ndarray:
    validate(obs)
    return np.array([*obs["center"], obs["yaw"], *obs["dimensions"]], dtype=float)


def rectangle(box: dict, projection: np.ndarray, shape: tuple) -> list | None:
    length, width, height = box["dimensions"]
    c, s = np.cos(box["yaw"]), np.sin(box["yaw"])
    points = SIGNS * [length / 2, height / 2, width / 2]
    points = points @ np.array([[c, 0, -s], [0, 1, 0], [s, 0, c]]) + box["center"]
    uv = points @ projection[:, :3].T + projection[:, 3]
    if np.any(uv[:, 2] <= 1e-5):
        return None
    xy = uv[:, :2] / uv[:, 2:3]
    limits = [shape[1], shape[0]]
    lo = np.clip(xy.min(0), 0, limits)
    hi = np.clip(xy.max(0), 0, limits)
    return np.r_[lo, hi].tolist() if np.all(hi > lo) else None


@dataclass
class State:
    identity: int
    category: str
    x: np.ndarray
    covariance: np.ndarray
    streak: int = 1
    lost: int = 0

    def box(self) -> dict:
        return {
            "id": self.identity,
            "category": self.category,
            "center": self.x[:3].tolist(),
            "yaw": float(self.x[3]),
            "dimensions": self.x[4:7].tolist(),
        }

    def predict(self, dt: float) -> None:
        transition = np.eye(10)
        transition[:3, 7:] = dt * np.eye(3)
        process = (
            np.diag([0.025, 0.025, 0.025, 0.025, 0.01, 0.01, 0.01, 1.0, 1.0, 1.0]) * dt
        )
        self.x = transition @ self.x
        self.covariance = transition @ self.covariance @ transition.T + process
        self.lost += 1

    def update(self, obs: dict) -> None:
        innovation = measurement(obs) - H @ self.x
        innovation[3] = (innovation[3] + np.pi / 2) % np.pi - np.pi / 2
        cross = self.covariance @ H.T
        gain = np.linalg.solve(H @ cross + R, cross.T).T
        self.x += gain @ innovation
        self.x[3] = (self.x[3] + np.pi) % (2 * np.pi) - np.pi
        residual = np.eye(10) - gain @ H
        self.covariance = residual @ self.covariance @ residual.T + gain @ R @ gain.T
        self.streak += 1
        self.lost = 0


def run(frames: list[dict], projection: np.ndarray) -> list[dict]:
    """LiDAR only, online in the successive rectified camera coordinates."""
    active = []
    counter = 0
    output = []
    projection = np.asarray(projection, dtype=float)
    for i, frame in enumerate(frames):
        dt = frame["t"] - frames[i - 1]["t"] if i else 0.1
        if not np.isfinite(dt) or dt <= 0 or frame["frame"] != i:
            raise ValueError("invalid event order")
        for track in active:
            track.predict(dt)
        observations = [
            obs for obs in frame["observations"] if obs["sensor"] == "lidar"
        ]
        matches = []
        for category in ("Car", "Pedestrian"):
            rows = [tr for tr in active if tr.category == category]
            cols = [k for k, o in enumerate(observations) if o["category"] == category]
            scores = overlaps(
                [tr.box() for tr in rows], [observations[k] for k in cols]
            )
            left, right = linear_sum_assignment(-scores)
            for a, b in zip(left, right):
                if scores[a, b] < 0.1:
                    continue
                rows[a].update(observations[cols[b]])
                matches.append((rows[a].identity, cols[b], float(scores[a, b])))
        used = {k for _, k, _ in matches}
        for k, obs in enumerate(observations):
            if k not in used:
                counter += 1
                active.append(
                    State(
                        counter,
                        obs["category"],
                        np.r_[measurement(obs), np.zeros(3)],
                        np.diag([1.0] * 7 + [100.0] * 3),
                    )
                )
        active = [tr for tr in active if tr.lost < 3]
        tracks = []
        for tr in active:
            if tr.lost:
                tr.streak = 0
            if tr.streak < 3:
                continue
            box = tr.box()
            bbox = rectangle(box, projection, frame["shape"])
            if bbox is not None:
                tracks.append(
                    dict(
                        box,
                        bbox=bbox,
                        x=tr.x.tolist(),
                        covariance=tr.covariance.tolist(),
                    )
                )
        output.append(
            {
                "frame": i,
                "t": frame["t"],
                "pose": frame["pose"],
                "tracks": tracks,
                "associations": matches,
            }
        )
    return output
