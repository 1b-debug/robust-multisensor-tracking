"""World-frame tracking with one causal noise history per track and sensor."""

from dataclasses import dataclass, field
import numpy as np
from scipy.optimize import linear_sum_assignment
from robotics_estimation import AdaptiveNoise, predict, update
from lifecycle import Lifecycle
from geometry import Array, transform, project
from sensors import Observation

H = np.eye(3, 6)


def assign(cost: Array, limit: float) -> list[tuple[int, int]]:
    """Maximize admissible cardinality before minimizing nonnegative cost."""
    if not cost.size:
        return []
    valid = np.isfinite(cost) & (cost <= limit)
    rows, cols = linear_sum_assignment(np.where(valid, cost, (min(cost.shape) + 1) * (limit + 1)))
    return [(int(i), int(j)) for i, j in zip(rows, cols) if valid[i, j]]


def overlap(a: list[float], b: list[float]) -> float:
    width = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    height = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    intersection = width * height
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - intersection
    return intersection / union if union > 0 else 0.0


def pair(observations: list[Observation], mode: str) -> list[list[int]]:
    cameras = [i for i, o in enumerate(observations) if o.sensor == "camera" and mode != "L"]
    lasers = [i for i, o in enumerate(observations) if o.sensor == "lidar" and mode != "V"]
    costs = np.full((len(cameras), len(lasers)), np.inf)
    for i, a in enumerate(cameras):
        for j, b in enumerate(lasers):
            v, laser = observations[a], observations[b]
            if v.category != laser.category:
                continue
            iou = overlap(v.bbox, laser.bbox)
            distance = np.linalg.norm(np.subtract(v.center, laser.center))
            radius = 1.8 + v.center[2] * 0.12
            if iou > 0.03 and distance <= radius:
                costs[i, j] = distance / radius + 1 - iou
    groups = [[lasers[j], cameras[i]] for i, j in assign(costs, 2.0)]
    used = {i for g in groups for i in g}
    return groups + [[i] for i in cameras + lasers if i not in used]


@dataclass
class Track:
    id: int
    category: str
    x: Array
    covariance: Array
    life: Lifecycle
    dimensions: list[float]
    heading: Array
    noise: dict[str, AdaptiveNoise]
    support: list[int] = field(default_factory=list)


def variance(o: Observation, rotation: Array) -> Array:
    std = [0.65, 0.5, 0.85] if o.sensor == "lidar" else [1.0, 0.7, 2.8]
    return rotation @ np.diag(np.square(std)) @ rotation.T


def heading(o, rotation):
    return rotation @ np.array([np.cos(o.yaw), 0.0, -np.sin(o.yaw)])


class Fusion:
    def __init__(
        self,
        mode: str,
        backend: str = "numpy",
        max_age: int = 12,
        *,
        paired_birth=False,
        fixed_gate=False,
        common_initial_covariance=False,
    ):
        if mode not in {"V", "L", "F", "Q", "I", "QI"}:
            raise ValueError("invalid fusion method")
        self.mode = mode
        self.paired_birth = paired_birth
        self.fixed_gate = fixed_gate
        self.common_initial_covariance = common_initial_covariance
        self.backend = backend
        self.max_age = max_age
        self.tracks = []
        self.next_id = 1
        self.time = None
        self.frame = -1

    def step(self, frame: int, t: float, pose: Array, obs: list[Observation]) -> dict:
        if (
            frame != self.frame + 1
            or not np.isfinite(t)
            or (self.time is not None and t <= self.time)
        ):
            raise ValueError("nonconsecutive event or invalid timestamp")
        if (
            pose.shape != (4, 4)
            or not np.isfinite(pose).all()
            or not np.allclose(pose[3], [0, 0, 0, 1])
            or not np.allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=1e-5)
            or np.linalg.det(pose[:3, :3]) <= 0
        ):
            raise ValueError("invalid sensor pose")
        dt = 0 if self.time is None else t - self.time
        self.time, self.frame = t, frame
        rotation = pose[:3, :3]
        transition = np.eye(6)
        transition[:3, 3:] = dt * np.eye(3)
        gain = np.vstack([np.eye(3) * dt**2 / 2, np.eye(3) * dt])
        process = gain @ np.diag([9.0, 9.0, 1.0]) @ gain.T + np.eye(6) * 1e-7
        for track in self.tracks:
            track.x, track.covariance = predict(
                track.x, track.covariance, transition, process, self.backend
            )
            track.support = []
        groups = pair(obs, self.mode)
        points = [transform(pose, np.array(o.center)) for o in obs]
        costs = np.full((len(self.tracks), len(groups)), np.inf)
        for i, track in enumerate(self.tracks):
            for j, g in enumerate(groups):
                if track.category == obs[g[0]].category:
                    distance = np.linalg.norm(points[g[0]] - track.x[:3])
                    costs[i, j] = distance / (2.5 + 0.35 * track.life.misses)
        used = set()
        diagnostics = []
        for i, j in assign(costs, 1.0):
            track = self.tracks[i]
            for k in groups[j]:
                o = obs[k]
                history = track.noise[o.sensor]
                scale = history.scale(o.quality)
                measurement = variance(o, rotation) * scale
                residual = points[k] - track.x[:3]
                reference = (
                    np.eye(3) * 0.25 if self.fixed_gate else track.covariance[:3, :3]
                ) + variance(o, rotation)
                gate = float(residual @ np.linalg.solve(reference, residual))
                accepted = gate <= 16.27
                nis = None
                if accepted:
                    track.x, track.covariance, nis, _ = update(
                        track.x, track.covariance, points[k], H, measurement, backend=self.backend
                    )
                    history.observe(nis, 3)
                    track.support.append(k)
                diagnostics.append(
                    dict(
                        id=track.id,
                        obs=k,
                        cost=float(costs[i, j]),
                        scale=scale,
                        residual=residual.tolist(),
                        gate=gate,
                        nis=nis,
                        accepted=accepted,
                    )
                )
            if track.support:
                used.add(j)
                primary = obs[track.support[0]]
                if primary.sensor == "lidar":
                    track.dimensions = primary.dimensions
                    track.heading = heading(primary, rotation)
        for track in self.tracks:
            track.life.update(frame, bool(track.support))
        self.tracks = [tr for tr in self.tracks if tr.life.status != "deleted"]
        for j, g in enumerate(groups):
            if j in used or (self.paired_birth and self.mode not in ("V", "L") and len(g) < 2):
                continue
            k = g[0]
            o = obs[k]
            policy = self.mode if self.mode not in ("V", "L") else "F"
            noise = {s: AdaptiveNoise(policy) for s in ("camera", "lidar")}
            covariance = np.eye(6) * 25
            initial_scale = (
                1.0 if self.common_initial_covariance else noise[o.sensor].scale(o.quality)
            )
            covariance[:3, :3] = variance(o, rotation) * initial_scale
            life = Lifecycle(max_age=self.max_age, min_hits=2)
            life.update(frame, True)
            self.tracks.append(
                Track(
                    self.next_id,
                    o.category,
                    np.r_[points[k], np.zeros(3)],
                    covariance,
                    life,
                    o.dimensions,
                    heading(o, rotation),
                    noise,
                    [k],
                )
            )
            self.next_id += 1
        inverse = np.linalg.inv(pose)
        outputs = []
        for track in self.tracks:
            direction = inverse[:3, :3] @ track.heading
            outputs.append(
                dict(
                    id=track.id,
                    category=track.category,
                    center=transform(inverse, track.x[:3]).tolist(),
                    dimensions=track.dimensions,
                    yaw=float(np.arctan2(-direction[2], direction[0])),
                    x=track.x.tolist(),
                    covariance=track.covariance.tolist(),
                    status=track.life.status,
                    misses=track.life.misses,
                    recovered=track.life.recovered,
                    support=track.support,
                    forecast={
                        str(k / 10): (track.x[:3] + k / 10 * track.x[3:]).tolist()
                        for k in range(1, 21)
                    },
                )
            )
        return dict(
            frame=frame, t=t, pose=pose.tolist(), groups=groups, updates=diagnostics, tracks=outputs
        )


def visible_tracks(result: dict, projection: Array, shape: tuple) -> list[dict]:
    selected = []
    signs = np.array([[a, b, c] for a in (-1, 1) for b in (-1, 1) for c in (-1, 1)])
    for tr in result["tracks"]:
        if tr["status"] != "confirmed":
            continue
        length, w, h = tr["dimensions"]
        c, s = np.cos(tr["yaw"]), np.sin(tr["yaw"])
        corners = (signs * [length, h, w] / 2) @ np.array([[c, 0, -s], [0, 1, 0], [s, 0, c]]) + tr[
            "center"
        ]
        uv, ok = project(projection, corners)
        if not ok.all():
            continue
        box = np.clip([uv.min(0), uv.max(0)], 0, [shape[1], shape[0]])
        if (box[1] > box[0]).all():
            selected.append(dict(tr, bbox=box.flatten().tolist()))
    return selected
