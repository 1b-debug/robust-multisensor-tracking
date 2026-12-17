"""Derive training/development quality labels after LiDAR-only proposal generation."""

import argparse
import inspect
import json
import os
import struct
import tempfile
import zlib
from collections import defaultdict
from hashlib import sha256
from pathlib import Path

import cv2
import numpy as np

from geometry import Calibration
from sensors import clusters, lidar_candidates

from . import sample

ROOT = Path(__file__).resolve().parents[1]
SPLIT = ROOT / "configs/split.json"
TRAIN = tuple(f"{i:04}" for i in range(1, 10))
DEV = "0000"


def digest(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def partition(seq: str) -> dict:
    if seq not in (DEV, *TRAIN):
        raise ValueError("Quality training accepts only 0001–0009 and development 0000")
    spec = next(row for row in json.loads(SPLIT.read_bytes()) if row["sequence"] == seq)
    if spec["split"] != ("development" if seq == DEV else "train"):
        raise ValueError("Partition mismatch")
    return spec


def recipe(seq: str) -> dict:
    spec = partition(seq)
    return {
        "sequence": seq,
        "split": digest(SPLIT),
        "spec": spec,
        "version": 1,
        "source": digest(Path(__file__)),
        "sampling": sha256(inspect.getsource(sample).encode()).hexdigest(),
        "geometry": digest(ROOT / "geometry.py"),
        "candidates": sha256(
            (inspect.getsource(clusters) + inspect.getsource(lidar_candidates)).encode()
        ).hexdigest(),
        "opencv": cv2.__version__,
        "numpy": np.__version__,
    }


def parse(rows: list[list[str]]) -> tuple[list, list]:
    targets, ignore = [], []
    for row in rows:
        kind = row[2]
        if kind in ("DontCare", "Van", "Person_sitting"):
            ignore.append(list(map(float, row[6:10])))
        if kind not in ("Car", "Pedestrian") or int(row[1]) < 0:
            continue
        height, width, length, x, y, z = map(float, row[10:16])
        if min(height, width, length, z) <= 0:
            continue
        targets.append((kind, np.array([x, y - height / 2, z])))
    return targets, ignore


def classify(observation, targets: list, ignore: list, width: int, height: int) -> int:
    """-1 excludes uncertain negatives. Quality is local support, not one-to-one AP."""
    x1, y1, x2, y2 = observation.bbox
    x, y = (x1 + x2) / 2, (y1 + y2) / 2
    if not (0 <= x < width and 0 <= y < height):
        return -1
    threshold = 2.0 if observation.category == "Car" else 0.8
    for category, center in targets:
        if (
            category == observation.category
            and np.linalg.norm(center - observation.center) <= threshold
        ):
            return 1
    if any(a <= x <= c and b <= y <= d for a, b, c, d in ignore):
        return -1
    return 0


def verified(out: Path, seq: str) -> Path:
    path = out / (seq + ".npz")
    record = json.loads((out / (seq + ".json")).read_bytes())
    if record["recipe"] != recipe(seq) or record["sha256"] != digest(path):
        raise ValueError("Incompatible feature cache. Use a new output directory.")
    return path


def build(data: Path, out: Path, seq: str) -> None:
    config = recipe(seq)
    spec = config["spec"]
    meta = out / (seq + ".json")
    if meta.exists():
        print("Verified", verified(out, seq), flush=True)
        return
    for kind in ("calib", "label_02"):
        if digest(data / kind / (seq + ".txt")) != spec["sha256"][kind]:
            raise ValueError(f"Incorrect {seq} {kind}")
    calibration = Calibration.read(data / "calib" / (seq + ".txt"))
    annotations = defaultdict(list)
    for line in (data / "label_02" / (seq + ".txt")).read_text().splitlines():
        annotations[int(line.split()[0])].append(line.split())
    with (data / "image_02" / seq / "000000.png").open("rb") as stream:
        header = stream.read(24)
    if header[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError("Expected PNG")
    width, height = struct.unpack(">II", header[16:24])
    points, records, crc, hashes = [], [], [], []
    ignored = 0
    for i in range(spec["frames"]):
        if i in spec["missing"]["velodyne"]:
            crc.append(None)
            hashes.append(None)
            continue
        payload = (data / "velodyne" / seq / f"{i:06}.bin").read_bytes()
        hashes.append(sha256(payload).hexdigest())
        crc.append(zlib.crc32(payload))
        scan = np.frombuffer(payload, dtype="<f4").reshape(-1, 4)
        candidates = lidar_candidates(scan, calibration)
        targets, ignore = parse(annotations[i])
        for idx, (o, cluster) in enumerate(candidates):
            label = classify(o, targets, ignore, width, height)
            if label < 0:
                ignored += 1
                continue
            points.append(sample(cluster))
            records.append([i, idx, int(o.category == "Car"), o.quality, label])
    if (
        sha256(json.dumps(crc).encode()).hexdigest()
        != spec["ordered_crc_sha256"]["velodyne"]
    ):
        raise ValueError("Source scans failed ordered CRC validation")
    records = np.array(records, dtype=np.float32)
    with tempfile.NamedTemporaryFile(dir=out, delete=False) as f:
        np.savez(f, points=np.stack(points), rows=records)
    path = out / (seq + ".npz")
    os.replace(f.name, path)
    stats = {
        "n": len(records),
        "positive": int(records[:, -1].sum()),
        "ignored": ignored,
    }
    record = {"recipe": config, "stats": stats, "scans": hashes, "sha256": digest(path)}
    with tempfile.NamedTemporaryFile("w", dir=out, delete=False) as f:
        json.dump(record, f, indent=2)
    os.replace(f.name, meta)
    print(seq, stats, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("sequences", nargs="+", choices=(DEV, *TRAIN))
    args = parser.parse_args()
    cv2.setNumThreads(1)
    args.out.mkdir(parents=True, exist_ok=True)
    for sequence in args.sequences:
        build(args.data, args.out, sequence)
