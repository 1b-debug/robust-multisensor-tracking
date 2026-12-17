"""Verified raw input to per-sensor detections. Labels never enter this module."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
import time
import zlib
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np

import geometry
import sensors
from geometry import Calibration, ego_pose
from point_quality import PointQuality

ROOT = Path(__file__).resolve().parent
SPLIT = ROOT / "configs/split.json"


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def encoded(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()


def publish(path: Path, obj: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        stream.write(encoded(obj))
    os.replace(stream.name, path)


def load_or_build(path: Path, key: dict, build) -> dict:
    signature = sha(encoded(key))
    if path.exists():
        record = json.loads(path.read_bytes())
        if record["signature"] != signature or sha(encoded(record["payload"])) != record["digest"]:
            raise ValueError(f"cache mismatch: {path.name}")
        return record
    payload = build()
    record = dict(signature=signature, digest=sha(encoded(payload)), payload=payload)
    publish(path, record)
    return record


def time_mask(sequence: str, frame: int, count: int, sensor: str, seed: int) -> np.ndarray:
    # Same uniform stream for all density levels, so 25% is nested in 50%.
    rng = np.random.default_rng(
        np.random.SeedSequence([int(sequence), frame, seed, 1 if sensor == "lidar" else 0])
    )
    return rng.random(count)


def read_raw(data: Path, seq: str, frame: int, spec: dict) -> dict:
    payload = {}
    for name, path, suffix in [
        ("image_2", "image_02", ".png"),
        ("image_3", "image_03", ".png"),
        ("velodyne", "velodyne", ".bin"),
    ]:
        if frame in spec["missing"][name]:
            payload[name] = None
            continue
        source = data / path / seq / f"{frame:06}{suffix}"
        if not source.is_file():
            raise FileNotFoundError(
                f"Missing {name} {seq}/{frame:06}. Obtain KITTI Tracking training data."
            )
        payload[name] = source.read_bytes()
    return payload


def images(raw: dict, gain: float) -> tuple:
    result = []
    for name in ("image_2", "image_3"):
        image = cv2.imdecode(np.frombuffer(raw[name], np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"corrupt {name}")
        if gain != 1.0:
            image = np.rint(image.astype(np.float32) * gain).clip(0, 255).astype(np.uint8)
        result.append(image)
    return tuple(result)


def windows(n: int, duration: int):
    """Half-open intervals, 10 Hz, leaving a one-second recovery window."""
    return [(i, i + duration) for i in range(20, n - duration - 9, 60)]


def camera_observations(raw, gain, cal, detector, occlude=False):
    left, right = images(raw, gain)
    if occlude:
        for image in (left, right):
            h, w = image.shape[:2]
            image[h // 3 : 9 * h // 10, 2 * w // 5 : 3 * w // 5] = 0
    obs = sensors.stereo(left, right, cal, detector)
    return {"shape": list(left.shape), "observations": [asdict(o) for o in obs]}


def laser_observations(raw, mask, density, cal, models):
    if raw["velodyne"] is None:
        return {"observations": [], "reason": "missing scan", "scores": {}}
    scan = np.frombuffer(raw["velodyne"], "<f4").reshape(-1, 4)
    keep = mask < density
    candidates = sensors.lidar_candidates(scan[keep], cal)
    groups = [g for _, g in candidates]
    return {
        "observations": [asdict(o) for o, _ in candidates],
        "scores": {name: model(groups).tolist() for name, model in models.items()},
        "mask": sha(np.packbits(keep).tobytes()),
        "total": len(scan),
        "kept": int(keep.sum()),
    }


def build_sequence(
    data: Path,
    seq: str,
    cache: Path,
    weights: Path,
    point_models: list[Path],
    seed: int,
    gains: list[float],
    densities: list[float],
    partition: str,
) -> Path:
    import detector
    import onnxruntime

    if any(not 0 < x <= 1 for x in gains + densities):
        raise ValueError("invalid sensor level")
    spec = next(s for s in json.loads(SPLIT.read_bytes()) if s["sequence"] == seq)
    if spec["split"] != partition:
        raise ValueError("partition mismatch")
    cal = Calibration.read(data / "calib" / f"{seq}.txt")
    oxts = data / "oxts" / f"{seq}.txt"
    if cal.digest != spec["sha256"]["calib"] or sha(oxts.read_bytes()) != spec["sha256"]["oxts"]:
        raise ValueError("calibration or pose digest mismatch")
    poses = np.loadtxt(oxts)
    if len(poses) != spec["frames"]:
        raise ValueError("pose length mismatch")
    cv2.setNumThreads(2)
    model = detector.Detector(weights, 640, "cpu")
    models = {p.resolve().parent.name: PointQuality(p) for p in point_models}
    if len(models) != len(point_models):
        raise ValueError("point model parent names must be distinct")
    recipe = {
        "schema": 1,
        "seq": seq,
        "split": partition,
        "split_hash": sha(SPLIT.read_bytes()),
        "calibration": cal.digest,
        "seed": seed,
        "weights": sha(weights.read_bytes()),
        "size": 640,
        "gain": gains,
        "density": densities,
        "point_models": {p.resolve().parent.name: sha(p.read_bytes()) for p in point_models},
        "source": {
            p.name: sha(p.read_bytes())
            for p in [
                Path(__file__),
                Path(sensors.__file__),
                Path(geometry.__file__),
                Path(detector.__file__),
                ROOT / "point_quality/__init__.py",
            ]
        },
        "versions": [cv2.__version__, np.__version__, onnxruntime.__version__],
    }
    signature = sha(encoded(recipe))
    folder = cache / partition / seq / signature
    publish(folder / "recipe.json", recipe)
    crcs = {key: [] for key in spec["missing"]}
    index = []
    occluded = {i for a, b in windows(len(poses), 10) for i in range(a, b)}
    for frame, pose in enumerate(poses):
        start = time.perf_counter()
        raw = read_raw(data, seq, frame, spec)
        digests = {k: sha(v) if v is not None else None for k, v in raw.items()}
        for name, body in raw.items():
            crcs[name].append(zlib.crc32(body) if body is not None else None)
        mask = time_mask(seq, frame, len(raw["velodyne"] or b"") // 16, "lidar", seed)
        io = time.perf_counter() - start
        key = {"recipe": signature, "frame": frame, "raw": digests}

        def process():
            timings = {"read_checks_s": io}
            camera = {}
            lasers = {}
            for gain in gains:
                tic = time.perf_counter()
                camera[str(gain)] = camera_observations(raw, gain, cal, model)
                timings[f"camera_{gain}_s"] = time.perf_counter() - tic
            if frame in occluded:
                tic = time.perf_counter()
                camera["occlusion"] = camera_observations(raw, 1.0, cal, model, True)
                timings["camera_occlusion_s"] = time.perf_counter() - tic
            for density in densities:
                tic = time.perf_counter()
                lasers[str(density)] = laser_observations(raw, mask, density, cal, models)
                timings[f"lidar_{density}_s"] = time.perf_counter() - tic
            return {
                "frame": frame,
                "t": frame / 10,
                "source": digests,
                "pose": cal.world_from_camera(ego_pose(pose, poses[0])).tolist(),
                "camera": camera,
                "lidar": lasers,
                "timing": timings,
            }

        record = load_or_build(folder / f"{frame:06}.json", key, process)
        index.append([record["signature"], record["digest"]])
        if frame % 50 == 0:
            print(seq, frame, signature, flush=True)
    for name, values in crcs.items():
        if sha(json.dumps(values).encode()) != spec["ordered_crc_sha256"][name]:
            raise ValueError(f"{seq} CRC mismatch: {name}")
    publish(
        folder / "complete.json",
        {"recipe": signature, "frames": index, "digest": sha(encoded(index))},
    )
    return folder


def read_sequence(folder: Path):
    recipe = json.loads((folder / "recipe.json").read_bytes())
    meta = json.loads((folder / "complete.json").read_bytes())
    if sha(encoded(recipe)) != meta["recipe"] or sha(encoded(meta["frames"])) != meta["digest"]:
        raise ValueError("invalid sequence receipt")
    for i, (signature, digest) in enumerate(meta["frames"]):
        row = json.loads((folder / f"{i:06}.json").read_bytes())
        payload = row["payload"]
        if (
            payload["frame"] != i
            or row["signature"] != signature
            or row["digest"] != digest
            or sha(encoded(payload)) != digest
        ):
            raise ValueError(f"bad frame receipt {i}")
        yield payload


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("cache", type=Path)
    parser.add_argument("weights", type=Path)
    parser.add_argument("--point-models", nargs="*", type=Path, default=[])
    parser.add_argument("--seq", required=True, nargs="+")
    parser.add_argument(
        "--partition", choices=["development", "train", "evaluation"], default="development"
    )
    parser.add_argument("--seed", type=int, default=731)
    parser.add_argument("--gains", type=float, nargs="+", default=[1.0, 0.25])
    parser.add_argument("--densities", type=float, nargs="+", default=[1.0, 0.5, 0.25])
    args = vars(parser.parse_args())
    for sequence in args.pop("seq"):
        print(build_sequence(seq=sequence, **args), flush=True)
