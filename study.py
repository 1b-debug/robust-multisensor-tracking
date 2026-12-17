"""Paired KITTI replay. Detection and filtering are blind to labels."""

from __future__ import annotations
import argparse
from dataclasses import replace
import gzip
import json
import os
from pathlib import Path
import shutil
import sys
import time

import numpy as np
from geometry import Calibration
from sensors import Observation
from observation_cache import SPLIT, encoded, publish, read_sequence, windows

ROOT = Path(__file__).resolve().parent
for name in ("robotics-state-estimation", "mot17-kalman-tracker"):
    sys.path.insert(0, str(ROOT.parent / name))

LEVELS = {
    "clean": ("1.0", "1.0"),
    "dark": ("0.25", "1.0"),
    "half": ("1.0", "0.5"),
    "sparse": ("1.0", "0.25"),
    "joint": ("0.25", "0.25"),
    "occlusion": ("1.0", "1.0"),
}
GAPS = {f"{s}{n}": (s, n) for s in ("camera", "lidar", "both") for n in (5, 10, 20)}
CONDITIONS = tuple(LEVELS) + tuple(GAPS)
MODES = (
    "V",
    "L",
    "F",
    "Q",
    "I",
    "QI",
    "F24",
    "Ffix",
    "QIfix",
    "Fsingle",
    "QIsingle",
    "QP17",
    "QP29",
    "QP43",
    "screen17",
)


def select(row: dict, condition: str, active: bool, method: str) -> tuple:
    gain, density = LEVELS.get(condition, ("1.0", "1.0"))
    if condition == "occlusion" and active:
        gain = "occlusion"
    drop = GAPS[condition][0] if active and condition in GAPS else None
    camera = row["camera"][gain]
    laser = row["lidar"][density]
    vision = (
        [] if drop in ("camera", "both") else [Observation(**o) for o in camera["observations"]]
    )
    points = [] if drop in ("lidar", "both") else [Observation(**o) for o in laser["observations"]]
    indices = list(range(len(points)))
    if points and method.startswith(("QP", "screen")):
        scores = laser["scores"]["pointnet-v1-s" + method[-2:]]
        if len(scores) != len(points) or not np.all(
            (np.array(scores) >= 0) & (np.array(scores) <= 1)
        ):
            raise ValueError("invalid point scores")
        if method.startswith("QP"):
            points = [replace(o, quality=q) for o, q in zip(points, scores, strict=True)]
        else:
            indices = [k for k, q in enumerate(scores) if q >= 0.5]
            points = [points[k] for k in indices]
    info = dict(
        gain=gain,
        density=density,
        drop=drop,
        mask=laser.get("mask"),
        camera_count=len(vision),
        lidar_indices=indices,
    )
    # Exclude inaccessible sensors even from association diagnostics.
    if method == "L":
        vision = []
        info["camera_count"] = 0
    if method == "V":
        points = []
        info["lidar_indices"] = []
    return vision + points, camera["shape"], info


def replay(rows: list, cal: Calibration, method: str, condition: str, backend: str):
    from fusion import Fusion, visible_tracks
    from contracts import RiskMonitor

    monitor = RiskMonitor()

    if condition not in CONDITIONS or method not in MODES:
        raise ValueError("unregistered method or degradation")
    policy = method if method in ("V", "L", "Q", "I") else ("F" if method.startswith("F") else "QI")
    model = Fusion(
        policy,
        backend,
        max_age=24 if method == "F24" else 12,
        paired_birth=not method.endswith("single"),
        fixed_gate=method.endswith("fix"),
        common_initial_covariance=True,
    )
    periods = (
        windows(len(rows), GAPS.get(condition, ("", 10))[1])
        if condition in GAPS or condition == "occlusion"
        else []
    )
    active = {i for a, b in periods for i in range(a, b)}
    for i, row in enumerate(rows):
        if row["frame"] != i or row["t"] != i / 10:
            raise ValueError("nominal 10 Hz contract violated")
        obs, shape, trace = select(row, condition, i in active, method)
        start = time.perf_counter()
        result = model.step(i, row["t"], np.array(row["pose"]), obs)
        visible = visible_tracks(result, cal.left, shape)
        result["risk"] = monitor.step(result, visible)
        elapsed = time.perf_counter() - start
        result["visible"] = [dict(id=tr["id"], bbox=tr["bbox"]) for tr in visible]
        result["input"] = trace
        yield result, elapsed


def receipt(path: Path) -> str:
    import hashlib

    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def run(
    folder: Path,
    data: Path,
    out: Path,
    partition: str,
    methods: list,
    conditions: list,
    backend: str,
) -> None:
    import fusion
    import lifecycle
    import robotics_estimation
    import evaluation.metrics as metrics
    import evaluation.overlap as overlap
    from importlib.metadata import version

    recipe = json.loads((folder / "recipe.json").read_bytes())
    seq = recipe["seq"]
    spec = next(s for s in json.loads(SPLIT.read_bytes()) if s["sequence"] == seq)
    cal = Calibration.read(data / "calib" / f"{seq}.txt")
    if not (
        partition == spec["split"] == recipe["split"]
        and cal.digest == recipe["calibration"] == spec["sha256"]["calib"]
        and recipe["split_hash"] == receipt(SPLIT)
    ):
        raise ValueError("partition or sensor provenance mismatch")
    rows = list(read_sequence(folder))
    if len(rows) != spec["frames"]:
        raise ValueError("incomplete frame count")
    source = {
        m.__name__: receipt(Path(m.__file__))
        for m in (fusion, lifecycle, robotics_estimation, metrics, overlap)
    }
    source["study"] = receipt(Path(__file__))
    source["contracts"] = receipt(ROOT / "contracts/__init__.py")
    if backend == "cpp":
        source["cpp"] = receipt(Path(os.environ["ROBOTICS_ESTIMATION_LIB"]))
    base = dict(
        sequence=seq,
        partition=partition,
        source=source,
        cache=receipt(folder / "complete.json"),
        backend=backend,
        versions={k: version(k) for k in ("trackeval", "numpy", "scipy")},
    )
    for condition in conditions:
        periods = (
            windows(len(rows), GAPS.get(condition, ("", 10))[1])
            if condition in GAPS or condition == "occlusion"
            else []
        )
        outages = tuple((a / 10, b / 10) for a, b in periods)
        for method in methods:
            dest = out / partition / seq / condition / method
            dest.mkdir(parents=True, exist_ok=True)
            if shutil.disk_usage(dest).free < 45 * 2**30:
                raise RuntimeError("disk reserve")
            key = dict(**base, method=method, condition=condition)
            done = dest / "result.json"
            if done.exists():
                old = json.loads(done.read_bytes())
                if old["key"] != key or any(
                    receipt(dest / p) != v for p, v in old["hashes"].items()
                ):
                    raise ValueError("prior result conflict")
                continue
            attempt = dest / str(time.time_ns())
            attempt.mkdir()
            trace = attempt / "tracks.jsonl.gz"
            times = []
            frames = []
            with gzip.open(trace, "xb", compresslevel=2) as stream:
                for r, elapsed in replay(rows, cal, method, condition, backend):
                    times.append(elapsed)
                    stream.write(encoded(r) + b"\n")
                    mapping = {v["id"]: v["bbox"] for v in r["visible"]}
                    tracks = [
                        dict(tr, bbox=mapping[tr["id"]])
                        for tr in r["tracks"]
                        if tr["id"] in mapping
                    ]
                    frames.append(dict(frame=r["frame"], t=r["t"], pose=r["pose"], tracks=tracks))
            labels = data / "label_02" / f"{seq}.txt"
            if receipt(labels) != spec["sha256"]["label_02"]:
                raise ValueError("label digest mismatch")
            summary = {}
            for category in ("Car", "Pedestrian"):
                report = metrics.evaluate(frames, labels, category, outages=outages)
                with gzip.open(attempt / (category + ".json.gz"), "xb", compresslevel=2) as f:
                    f.write(encoded(report))
                summary[category] = {k: report[k] for k in ("2d", "3d", "diagnostics")}
            hashes = {p.relative_to(dest).as_posix(): receipt(p) for p in attempt.iterdir()}
            timing = dict(
                warmup=10,
                n=len(times) - 10,
                ms=np.percentile(times[10:], [50, 95]).tolist(),
                fps=(len(times) - 10) / sum(times[10:]),
            )
            timing["ms"] = [v * 1000 for v in timing["ms"]]
            publish(
                done, dict(key=key, hashes=hashes, summary=summary, timing=timing, outages=outages)
            )
            print(seq, condition, method, summary["Car"]["3d"]["HOTA"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("folder", "data", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--partition", choices=["development", "evaluation"], default="development")
    parser.add_argument("--methods", nargs="+", choices=MODES, required=True)
    parser.add_argument("--conditions", nargs="+", choices=CONDITIONS, required=True)
    parser.add_argument("--backend", choices=["numpy", "cpp"], default="numpy")
    run(**vars(parser.parse_args()))
