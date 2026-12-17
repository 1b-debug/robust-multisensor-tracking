"""Closed-loop longitudinal risk and lateral path control at 10 Hz."""

from dataclasses import asdict
from math import cos, sin
from time import perf_counter
import numpy as np
from control import Path, Vehicle, pure_pursuit, clip_steering
from fusion import Fusion
from .render import camera_pose, relative, box_observations

DT = 0.1
GOAL = 57.0
LIMIT = 150


def actor_at(scene, t):
    """Independent deterministic external traffic, world axes forward and left."""
    if scene == "brake":
        # Decelerate 7 to 1 m/s, hold, then accelerate back to 7.
        u = np.clip(t - 1, 0, 1.5)
        v = np.clip(t - 4, 0, 3)
        return [
            float(20 + 7 * t - 2 * u * u - 6 * max(0, t - 2.5) + v * v + 6 * max(0, t - 7)),
            0.0,
            float(7 - 4 * u + 2 * v),
            0.0,
        ]
    if scene == "merge":
        return [17 + 4 * t, max(0.0, 14 - 4 * t), 4.0, -4.0 if t < 3.5 else 0.0]
    raise ValueError("unknown scene")


def ttc(gap, closing):
    if gap < 0 or closing <= 1e-6:
        return None
    return gap / closing


def ideal(actor):
    x, y, vx, vy = actor
    return [
        {
            "id": 1,
            "status": "confirmed",
            "x": [x, y, 0.78, vx, vy, 0],
            "forecast": {
                str(k / 10): [x + vx * k / 10, y + vy * k / 10, 0.78] for k in range(1, 21)
            },
        }
    ]


def plan(ego, speed, tracks):
    """Evaluate the 1 s predicted corridor. Cruise more cautiously on an empty track set."""
    risks = []
    fallback = True
    for tr in tracks:
        if tr["status"] != "confirmed":
            continue
        x, y = tr["x"][:2]
        future = tr.get("forecast", {}).get("1.0")
        if future is None or len(future) < 2 or not np.isfinite([x, y, *future]).all():
            continue
        fallback = False
        px, py = future[:2]
        if x < ego.x or min(abs(y), abs(py)) > 1.95:
            continue
        gap = x - ego.x - 5.5
        closing = speed - (px - x)
        target = float(np.clip(px - x + 0.65 * (gap - 2.0 - 0.9 * speed), 0.0, 10.0))
        risks.append(
            {
                "id": tr["id"],
                "gap": gap,
                "ttc": ttc(gap, closing),
                "target": target,
                "predicted_y": py,
                "predicted_gap": gap - closing,
            }
        )
    risk = min(risks, key=lambda r: r["target"], default=None)
    target = 6.0 if fallback else 10.0
    offset = 0.0
    if risk:
        target = risk["target"]
        offset = (
            -0.3
            * np.clip(risk["predicted_y"], -1, 1)
            * np.clip((16 - risk["predicted_gap"]) / 10, 0, 1)
        )
    path = Path([[ego.x - 5, 0], [ego.x + 6, offset], [ego.x + 16, offset], [ego.x + 30, 0]])
    steer = clip_steering(pure_pursuit(ego, path, speed, 2.7), 0.45)
    accel = float(np.clip(1.6 * (target - speed), -6, 2.5))
    return dict(
        speed=target, path=path.xy.tolist(), risk=risk, steer=steer, accel=accel, fallback=fallback
    )


def safety(ego, speed, actor):
    """Signed separation on the most separating axis of the two rectangles."""
    c, s = cos(ego.yaw), sin(ego.yaw)
    dx = actor[0] - ego.x - 1.35 * c
    dy = actor[1] - ego.y - 1.35 * s
    axes = [(1.0, 0.0), (0.0, 1.0), (c, s), (-s, c)]
    gap = max(
        abs(dx * a + dy * b)
        - 2.15 * abs(a * c + b * s)
        - 0.92 * abs(-a * s + b * c)
        - 2 * abs(a)
        - 0.92 * abs(b)
        for a, b in axes
    )
    longitudinal = dx - 2 - 2.15 * abs(c) - 0.92 * abs(s)
    overlap = abs(dy) <= 0.92 + 2.15 * abs(s) + 0.92 * abs(c)
    time = ttc(longitudinal, speed * c - actor[2]) if overlap else None
    return (0.0 if abs(gap) <= 1e-9 else gap), time


def run(
    scene,
    method,
    condition,
    seed,
    raw=None,
    intervene=None,
    disconnected=None,
    limit=LIMIT,
    save_raw=None,
):
    ego = Vehicle(0.0, 0.0, 0.0)
    speed = 10.0
    model = None if method == "O" else Fusion(method)
    rows = []
    for frame in range(limit + 1):
        t = round(frame * DT, 1)
        actor = actor_at(scene, t)
        pose = camera_pose(ego)
        center = relative(pose, actor)
        sensed = center if disconnected is None else np.array(disconnected[frame]["relative"])
        start = perf_counter()
        hashes = []
        if model is None:
            obs = []
            tracks = ideal(actor)
            updates = []
        else:
            if raw:
                obs, hashes = raw.sense(sensed, frame, seed, condition, save_raw)
            else:
                obs = box_observations(sensed, frame, seed, condition)
            if method == "V":
                obs = [o for o in obs if o.sensor == "camera"]
            result = model.step(frame, t, pose, obs)
            tracks = result["tracks"]
            updates = result["updates"]
        after = perf_counter()
        decision = plan(ego, speed, tracks)
        finish = perf_counter()
        # One signed acceleration impulse. Controller state, sensors and actor are unchanged.
        accel = decision["accel"] if intervene != frame else 2.5
        next_speed = float(np.clip(speed + accel * DT, 0, 12))
        acceleration = (next_speed - speed) / DT
        separation, time = safety(ego, speed, actor)
        rows.append(
            dict(
                frame=frame,
                t=t,
                clock=dict(
                    acquired=t,
                    received=t,
                    command=t,
                    integrated_to=round(t + DT, 1)
                    if separation > 0 and ego.x < GOAL and frame < limit
                    else None,
                ),
                actor=actor,
                ego=[ego.x, ego.y, ego.yaw, speed],
                pose=pose.tolist(),
                relative=center.tolist(),
                hashes=hashes,
                obs=[asdict(o) for o in obs],
                tracks=tracks,
                updates=updates,
                plan=decision,
                applied=acceleration,
                separation=separation,
                ttc=time,
                ms=[(after - start) * 1e3, (finish - after) * 1e3],
            )
        )
        if separation <= 0 or ego.x >= GOAL or frame == limit:
            break
        ego = ego.step(decision["steer"], (speed + next_speed) / 2, 2.7, DT)
        speed = next_speed
    return rows


def prediction_scores(rows, horizon):
    """Plan-selected forecasts and hold-position baseline on exactly the same origins."""
    errors = []
    for i, row in enumerate(rows[:-horizon]):
        risk = row["plan"]["risk"]
        if risk is None:
            continue
        track = next(t for t in row["tracks"] if t["id"] == risk["id"])
        actual = np.array([r["actor"][:2] for r in rows[i + 1 : i + 1 + horizon]])
        predicted = np.array([track["forecast"][str(j / 10)][:2] for j in range(1, horizon + 1)])
        errors.append(
            np.linalg.norm(
                actual[None, :, :]
                - np.stack((predicted, np.broadcast_to(track["x"][:2], actual.shape))),
                axis=2,
            )
        )
    return dict(
        eligible=max(0, len(rows) - horizon),
        used=len(errors),
        ade_cv_hold=np.mean(errors, axis=(0, 2)).tolist() if errors else None,
        fde_cv_hold=np.mean(np.array(errors)[:, :, -1], axis=0).tolist() if errors else None,
    )


def summary(rows):
    gaps = [r["separation"] for r in rows]
    times = [r["ttc"] for r in rows if r["ttc"] is not None]
    accelerations = np.array([r["applied"] for r in rows[:-1]])
    lateral = np.array([r["ego"][1] for r in rows])
    latency = np.array([r["ms"] for r in rows])
    completed = rows[-1]["ego"][0] >= GOAL and min(gaps) > 0
    return dict(
        collision=min(gaps) <= 0,
        completed=bool(completed),
        timeout=bool(not completed and min(gaps) > 0 and rows[-1]["frame"] >= LIMIT),
        stall_s=DT * sum(r["ego"][3] < 0.2 for r in rows[:-1]),
        duration=rows[-1]["t"],
        passage_s=rows[-1]["t"] if completed else None,
        min_separation=min(gaps),
        min_ttc=min(times, default=None),
        valid_ttc=len(times),
        lateral_rmse=float(np.sqrt(np.mean(lateral**2))),
        rms_accel=float(np.sqrt(np.mean(accelerations**2))),
        rms_jerk=float(np.sqrt(np.mean((np.diff(accelerations) / DT) ** 2))),
        fallback_frames=sum(r["plan"]["fallback"] for r in rows),
        cold_ms=latency[0].tolist(),
        p50_p95_ms=np.percentile(latency[5:], [50, 95], axis=0).tolist(),
        predictions={str(h / 10): prediction_scores(rows, h) for h in (5, 10, 20)},
        n=len(rows),
    )


def compare(base, intervention, index):
    changes = []
    for a, b in zip(base, intervention):
        changes.append(
            dict(
                frame=a["frame"],
                state=float(np.linalg.norm(np.subtract(a["ego"], b["ego"]))),
                actuator=b["applied"] - a["applied"],
                relative=float(np.linalg.norm(np.subtract(a["relative"], b["relative"]))),
                observed=a["obs"] != b["obs"],
                raw=a["hashes"] != b["hashes"],
                command=b["plan"]["accel"] - a["plan"]["accel"],
                actor=a["actor"] != b["actor"],
            )
        )
    pre = all(not any(v for k, v in d.items() if k != "frame") for d in changes[:index])
    post = changes[index + 1 :]
    valid = (
        pre
        and not any(d["actor"] for d in changes)
        and len(changes) > index
        and abs(changes[index]["actuator"]) > 1e-6
        and any(
            d["state"]
            and d["relative"]
            and d["observed"]
            and (not base[0]["hashes"] or d["raw"])
            and abs(d["command"]) > 1e-6
            for d in post
        )
    )
    return {"passed": bool(valid), "delta": changes}
