"""Dedicated 0.9.16 Town01 instance only. Never launches the server."""

import argparse
import hashlib
import json
import queue
import shutil
import time
from datetime import datetime
from pathlib import Path

import carla
import numpy as np

ROOT = Path(__file__).resolve().parents[1] / "runs/carla-probe"
DT = 0.1
MOUNTS = {
    "left": (1.6, -0.27, 1.85),
    "right": (1.6, 0.27, 1.85),
    "lidar": (1.6, 0.0, 1.85),
}
CAMERA = {"image_size_x": 640, "image_size_y": 320, "fov": 90, "sensor_tick": 0}
LASER = {
    "channels": 32,
    "points_per_second": 320000,
    "upper_fov": 10,
    "lower_fov": -25,
    "range": 60,
    "rotation_frequency": 10,
    "sensor_tick": 0,
    "noise_seed": 731,
}


def sync(q, frame):
    deadline = time.monotonic() + 15
    skipped = 0
    while True:
        msg = q.get(timeout=max(0, deadline - time.monotonic()))
        if msg.frame > frame:
            raise RuntimeError(f"sensor skipped frame {frame}")
        if msg.frame == frame:
            return msg, skipped
        skipped += 1


def control(points, speed):
    """Obstacle range proxy only. Never use actor state to drive."""
    x, y, z = points[:, :3].T
    mask = (np.abs(y) < 1.0) & (x > 1) & (x < 45) & (z > -1.4) & (z < 0.3)
    gap = float(np.percentile(x[mask], 5)) if mask.sum() >= 8 else None
    desired = 0.0 if gap is None else min(5.0, max(0.0, 0.55 * (gap - 6)))
    error = desired - speed
    throttle = float(np.clip(error * 0.28, 0, 0.48))
    brake = float(np.clip(-error * 0.22, 0, 1))
    return {
        "range_m": gap,
        "support": int(mask.sum()),
        "target": desired,
        "throttle": throttle,
        "brake": brake,
    }


def poses(road):
    for index, start in enumerate(road.get_spawn_points()):
        wp = road.get_waypoint(start.location)
        options = wp.next(21)
        if len(options) != 1 or wp.is_junction or options[0].is_junction:
            continue
        other = options[0].transform
        heading = float(
            np.dot(
                np.array(
                    [
                        wp.transform.get_forward_vector().x,
                        wp.transform.get_forward_vector().y,
                    ]
                ),
                np.array([other.get_forward_vector().x, other.get_forward_vector().y]),
            )
        )
        if (
            heading < 0.999
            or abs(wp.transform.get_right_vector().dot(other.location - wp.transform.location))
            > 0.2
        ):
            continue
        other.location.z += 0.35
        yield index, start, other


def trial(args, out):
    client = carla.Client("127.0.0.1", args.port)
    client.set_timeout(40.0)
    version = client.get_server_version()
    if version != client.get_client_version() or version != "0.9.16":
        raise ValueError("client/server mismatch")
    world = client.get_world()
    if (
        args.load_empty
        and not len(world.get_actors().filter("vehicle.*"))
        and not world.get_settings().synchronous_mode
    ):
        print("maps", client.get_available_maps(), flush=True)
        world = client.load_world("Town01")
    road = world.get_map()
    print("loaded", road.name, flush=True)
    if Path(road.name).name != "Town01" or len(world.get_actors().filter("vehicle.*")):
        raise RuntimeError("Use an empty dedicated Town01 server")
    original = world.get_settings()
    if original.synchronous_mode:
        raise RuntimeError("server already has synchronous ownership")
    conf = world.get_settings()
    conf.fixed_delta_seconds = DT
    conf.synchronous_mode = True
    conf.no_rendering_mode = False
    conf.substepping = True
    conf.max_substep_delta_time = 0.01
    conf.max_substeps = 10
    actors = []
    sensors = {}
    queues = {}
    rows = []
    try:
        world.apply_settings(conf)
        library = world.get_blueprint_library()
        bp = library.find("vehicle.tesla.model3")
        for index, start, stop in poses(road):
            ego = world.try_spawn_actor(bp, start)
            if not ego:
                continue
            lead = world.try_spawn_actor(bp, stop)
            if not lead:
                ego.destroy()
                continue
            actors.extend([ego, lead])
            break
        else:
            raise RuntimeError("no straight spawn pair")
        lead.apply_control(carla.VehicleControl(hand_brake=True))
        ego.apply_control(carla.VehicleControl(brake=1.0))
        for _ in range(20):
            world.tick()
        for name, (x, y, z) in MOUNTS.items():
            is_laser = name == "lidar"
            blueprint = library.find("sensor.lidar.ray_cast" if is_laser else "sensor.camera.rgb")
            for key, value in (LASER if is_laser else CAMERA).items():
                if key == "noise_seed" and not blueprint.has_attribute(key):
                    continue
                blueprint.set_attribute(key, str(value))
            sensor = world.spawn_actor(
                blueprint, carla.Transform(carla.Location(x=x, y=y, z=z)), attach_to=ego
            )
            actors.append(sensor)
            queues[name] = queue.Queue()
            sensors[name] = sensor
            sensor.listen(queues[name].put)
        metadata = {
            "version": version,
            "town": road.name,
            "spawn": index,
            "ego": start.get_matrix(),
            "lead": stop.get_matrix(),
            "mounts": MOUNTS,
            "camera": CAMERA,
            "lidar": LASER,
            "effective": {k: v.attributes for k, v in sensors.items()},
            "dt": DT,
            "port": args.port,
            "frames": args.frames,
            "impulse": args.impulse,
            "weather": str(world.get_weather()),
            "started": datetime.now().astimezone().isoformat(),
            "source": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        }
        (out / "meta.json").write_text(json.dumps(metadata, indent=2))
        with (out / "frames.jsonl").open("x") as f:
            for step in range(-10, args.frames):
                tic = time.perf_counter()
                frame = world.tick()
                snapshot = world.get_snapshot()
                stamp = snapshot.timestamp.elapsed_seconds
                if snapshot.frame != frame:
                    raise RuntimeError("unexpected second tick source")
                packets = {}
                for name, q in queues.items():
                    msg, skipped = sync(q, frame)
                    if abs(msg.timestamp - stamp) > 1e-5:
                        raise RuntimeError("timestamp mismatch")
                    packets[name] = (msg, skipped, (time.perf_counter() - tic) * 1000)
                if step < 0:
                    continue
                points = np.frombuffer(packets["lidar"][0].raw_data, dtype="<f4").reshape(-1, 4)
                speed = float(ego.get_velocity().length())
                command = control(points, speed)
                impulse = step == args.impulse
                throttle, brake = (0.0, 1.0) if impulse else (command["throttle"], command["brake"])
                ego.apply_control(carla.VehicleControl(throttle=throttle, brake=brake))
                row = {
                    "step": step,
                    "frame": frame,
                    "t": stamp,
                    "speed": speed,
                    "ego": ego.get_transform().get_matrix(),
                    "lead": lead.get_transform().get_matrix(),
                    "plan": command,
                    "throttle": throttle,
                    "brake": brake,
                    "points": len(points),
                    "sense_command_ms": (time.perf_counter() - tic) * 1000,
                    "sensors": {},
                }
                for name, (msg, skipped, ms) in packets.items():
                    data = bytes(msg.raw_data)
                    path = out / f"{step:04}-{name}.bin"
                    path.write_bytes(data)
                    row["sensors"][name] = {
                        "frame": msg.frame,
                        "t": msg.timestamp,
                        "skipped": skipped,
                        "received_ms": ms,
                        "matrix": msg.transform.get_matrix(),
                        "sha": hashlib.sha256(data).hexdigest(),
                    }
                row["total_ms"] = (time.perf_counter() - tic) * 1000
                print(json.dumps(row, allow_nan=False), file=f, flush=True)
                rows.append(row)
    finally:
        try:
            for sensor in sensors.values():
                sensor.stop()
            for actor in reversed(actors):
                actor.destroy()
        finally:
            world.apply_settings(original)
    return rows


def verify(out):
    rows = [json.loads(line) for line in (out / "frames.jsonl").read_text().splitlines()]
    meta = json.loads((out / "meta.json").read_bytes())
    if len(rows) != meta["frames"] or meta["dt"] != DT:
        raise ValueError("incomplete count")
    camera_std = []
    for k, r in enumerate(rows):
        if (
            r["step"] != k
            or r["frame"] != rows[0]["frame"] + k
            or abs(r["t"] - rows[0]["t"] - k * DT) > 1e-4
        ):
            raise ValueError("drift")
        for name in MOUNTS:
            s = r["sensors"][name]
            data = (out / f"{k:04}-{name}.bin").read_bytes()
            if (
                s["sha"] != hashlib.sha256(data).hexdigest()
                or s["frame"] != r["frame"]
                or abs(r["t"] - s["t"]) > 1e-5
            ):
                raise ValueError("corruption or misalignment")
            if name == "lidar":
                p = np.frombuffer(data, dtype="<f4").reshape(-1, 4)
                if not len(p) or not np.isfinite(p).all() or control(p, r["speed"]) != r["plan"]:
                    raise ValueError("bad scan or control mismatch")
            else:
                image = np.frombuffer(data, dtype=np.uint8).reshape(320, 640, 4)
                camera_std.append(float(image[:, :, :3].std()))
    if min(camera_std) < 1:
        raise ValueError("empty rendered image")
    latency = np.array([r["sense_command_ms"] for r in rows])
    summary = {
        "n": len(rows),
        "median_points": float(np.median([r["points"] for r in rows])),
        "min_rgb_std": min(camera_std),
        "observed": sum(r["plan"]["range_m"] is not None for r in rows),
        "displacement_m": float(
            np.linalg.norm(np.asarray(rows[-1]["ego"])[:3, 3] - np.asarray(rows[0]["ego"])[:3, 3])
        ),
        "p50_p95_ms": np.percentile(latency, [50, 95]).tolist(),
        "fps": 1000 / float(latency.mean()),
        "effective_fps": 1000 / float(np.mean([r["total_ms"] for r in rows])),
    }
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name")
    parser.add_argument("--port", type=int, default=23140)
    parser.add_argument("--frames", type=int, default=70)
    parser.add_argument("--impulse", type=int, default=-1)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--load-empty", action="store_true")
    a = parser.parse_args()
    if not a.name.isidentifier() or not 5 <= a.frames <= 120 or not -1 <= a.impulse < a.frames:
        parser.error("invalid experiment")
    folder = ROOT / a.name
    if not a.verify:
        if shutil.disk_usage(ROOT).free < 122 * 2**30:
            raise RuntimeError("disk reserve")
        folder.mkdir(parents=True, exist_ok=False)
        trial(a, folder)
    result = verify(folder)
    if not a.verify:
        (folder / "summary.json").write_text(json.dumps(result, indent=2))
    print(result)
