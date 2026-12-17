"""Synchronized pinhole billboard and scanner simulation; no annotation API."""

import hashlib
from pathlib import Path
import cv2
import numpy as np
from geometry import Calibration
from sensors import Observation, lidar, stereo

FOCAL = 460.0
BASELINE = 0.54
HEIGHT = 1.73
IMAGE = (320, 640)
R = np.array([[0.0, -1.0, 0.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0]])
P = np.array([[FOCAL, 0, 320, 0], [0, FOCAL, 160, 0], [0, 0, 1, 0.0]])
RIGHT = P.copy()
RIGHT[0, 3] = -BASELINE * FOCAL
T = np.eye(4)
T[:3, :3] = R
CAL = Calibration(
    P, RIGHT, T, np.eye(4), hashlib.sha256(np.concatenate((P, RIGHT, T[:3])).tobytes()).hexdigest()
)


def camera_pose(ego):
    c, s = np.cos(ego.yaw), np.sin(ego.yaw)
    pose = np.eye(4)
    pose[:3, :3] = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ R.T
    pose[:3, 3] = [ego.x, ego.y, HEIGHT]
    return pose


def relative(pose, actor):
    return pose[:3, :3].T @ (np.array([actor[0], actor[1], 0.78]) - pose[:3, 3])


def visible(center):
    x, _, z = center
    return 2.5 < z < 65 and abs(x) * FOCAL / z < 320


def pixels(center, width=1.84, height=1.56):
    x, y, z = center
    return [
        320 + FOCAL * (x - width / 2) / z,
        160 + FOCAL * (y - height / 2) / z,
        320 + FOCAL * (x + width / 2) / z,
        160 + FOCAL * (y + height / 2) / z,
    ]


def box_observations(center, frame, seed, condition):
    """Generate noisy boxes without forwarding the actor geometry or identity."""
    if not visible(center) or (condition == "occlusion" and 14 <= frame < 24):
        return []
    result = []
    for stream, sensor in enumerate(("camera", "lidar")):
        if condition == "outage" and sensor == "lidar" and 14 <= frame < 29:
            continue
        rng = np.random.default_rng([seed, frame, stream])
        loss = condition == "joint" and 10 <= frame < 40
        if rng.random() < (0.35 if loss else 0.03):
            continue
        sd = (
            np.array([0.18, 0.1, 0.35])
            if stream
            else np.array([0.28, 0.15, 0.4 + 0.0015 * center[2] ** 2])
        )
        multiplier = (3 if stream else 2) if loss else 1
        measured = center + rng.normal(size=3) * sd * multiplier
        if measured[2] <= 1:
            continue
        # A noisy score is an observation. No scheduled severity is exposed.
        q = float(np.clip(rng.normal(0.86 if not loss else 0.28, 0.13), 0.01, 0.99))
        result.append(
            Observation(
                sensor,
                "Car",
                measured.tolist(),
                [4.2, 1.8, 1.5],
                -np.pi / 2,
                q,
                q,
                pixels(measured, 1.8, 1.5),
                int(q * 100) if stream else 1,
            )
        )
    return result


def billboard(texture, center, shift):
    frame = np.empty((*IMAGE, 3), dtype=np.uint8)
    frame[:160] = [210, 195, 172]
    frame[160:] = [82, 82, 82]
    if visible(center):
        # A vertical textured quad on the rear face. Rectified horizontal disparity.
        surface = center.copy()
        surface[0] -= shift
        surface[2] -= 2.0
        x1, y1, x2, y2 = np.rint(pixels(surface)).astype(int)
        left, t, r, b = max(x1, 0), max(y1, 0), min(x2, 640), min(y2, 320)
        if left < r and t < b:
            patch = cv2.resize(texture, (x2 - x1, y2 - y1))
            frame[t:b, left:r] = patch[t - y1 : b - y1, left - x1 : r - x1]
    return frame


def scan_points(center, frame, seed):
    """Visible rear surface sampled on an approximately constant angular lattice."""
    if not visible(center):
        return np.empty((0, 4), np.float32)
    rng = np.random.default_rng([seed, frame, 2])
    x, _, z = center
    lateral, vertical = np.meshgrid(
        np.linspace(-0.92, 0.92, max(4, int(420 / z))),
        np.linspace(0.28, 1.55, max(3, int(200 / z))),
    )
    points = np.column_stack(
        [
            np.full(lateral.size, z - 2),
            -x + lateral.ravel(),
            vertical.ravel() - HEIGHT,
            np.ones(lateral.size),
        ]
    )
    points[:, :3] += rng.normal(0, 0.012, (len(points), 3))
    return points.astype(np.float32)


class Raw:
    def __init__(self, weights: Path, source: Path):
        from detector import Detector

        self.detector = Detector(weights, 640, "cpu")
        self.texture = cv2.imread(str(source))[169:303, 640:820].copy()
        if self.texture.shape != (134, 180, 3):
            raise ValueError("expected KITTI training/image_02/0003/000050.png")
        self.hashes = [hashlib.sha256(p.read_bytes()).hexdigest() for p in (weights, source)]

    def sense(self, center, frame, seed, condition, directory=None):
        left, right = [billboard(self.texture, center, shift) for shift in (0.0, BASELINE)]
        points = scan_points(center, frame, seed)
        if condition == "occlusion" and 14 <= frame < 24:
            # Opaque foreground screen fills the entire camera and blocks all target returns.
            left[:] = right[:] = 90
            points = np.empty((0, 4), np.float32)
        if condition == "joint" and 10 <= frame < 40:
            left, right = [(img * 0.25).astype(np.uint8) for img in (left, right)]
            points = points[np.random.default_rng([seed, frame, 3]).random(len(points)) < 0.25]
        elif condition == "outage" and 14 <= frame < 29:
            points = np.empty((0, 4), np.float32)
        if directory:
            np.savez_compressed(
                directory / f"{frame:04}.npz", left=left, right=right, points=points
            )
        obs = stereo(left, right, CAL, self.detector) + lidar(points, CAL)
        return obs, [hashlib.sha256(array.tobytes()).hexdigest() for array in (left, right, points)]
