"""Uncached KITTI 0010 CPU benchmark. Optionally compare every output to a sealed run."""

import argparse
import gzip
import json
import os
from pathlib import Path
import sys
from time import perf_counter as timer

import cv2
import numpy as np
import psutil

from observation_cache import (
    Calibration,
    ego_pose,
    read_raw,
    camera_observations,
    laser_observations,
    time_mask,
    SPLIT,
    encoded,
)
from study import ROOT, select
from matrix import read, digest, CONFIG


def run(data: Path, weights: Path, dll: Path, out: Path, reference: Path | None = None) -> None:
    if out.exists():
        raise FileExistsError(out)
    start = timer()
    sys.path.insert(0, str(ROOT.parent / "coco2017-scratch-detector"))
    import detector
    from fusion import Fusion, visible_tracks
    from contracts import RiskMonitor

    cfg = read(CONFIG)
    if digest(weights) != cfg["camera_sha256"]:
        raise ValueError("wrong camera model")
    os.environ["ROBOTICS_ESTIMATION_LIB"] = str(dll.resolve(strict=True))
    seq = "0010"
    (spec,) = [s for s in read(SPLIT) if s["sequence"] == seq]
    cal = Calibration.read(data / "calib" / f"{seq}.txt")
    posefile = data / "oxts" / f"{seq}.txt"
    if cal.digest != spec["sha256"]["calib"] or digest(posefile) != spec["sha256"]["oxts"]:
        raise ValueError("wrong calibration or poses")
    poses = np.loadtxt(posefile)
    cv2.setNumThreads(2)
    net = detector.Detector(weights, 640, "cpu")
    model = Fusion(
        "QI", "cpp", max_age=12, paired_birth=True, fixed_gate=False, common_initial_covariance=True
    )
    monitor = RiskMonitor()
    proc = psutil.Process()
    setup = timer() - start
    timings = []
    traces = []
    for i in range(spec["frames"]):
        t = timer()
        raw = read_raw(data, seq, i, spec)
        a = timer()
        camera = camera_observations(raw, 1.0, cal, net)
        b = timer()
        mask = time_mask(seq, i, len(raw["velodyne"]) // 16, "lidar", cfg["seed"])
        laser = laser_observations(raw, mask, 1.0, cal, {})
        c = timer()
        pose = cal.world_from_camera(ego_pose(poses[i], poses[0]))
        obs, shape, trace = select(
            {"camera": {"1.0": camera}, "lidar": {"1.0": laser}}, "clean", False, "QI"
        )
        row = model.step(i, i / 10, pose, obs)
        visible = visible_tracks(row, cal.left, shape)
        row["risk"] = monitor.step(row, visible)
        d = timer()
        row["visible"] = [dict(id=tr["id"], bbox=tr["bbox"]) for tr in visible]
        row["input"] = trace
        traces.append(encoded(row))
        timings.append([a - t, b - a, c - b, d - c, d - t])
    memory = proc.memory_info()
    if reference:
        folder = reference / "runs" / "evaluation" / seq / "clean" / "QI"
        files = read(folder / "result.json")["hashes"]
        (name,) = [k for k in files if k.endswith("tracks.jsonl.gz")]
        if digest(folder / name) != files[name]:
            raise ValueError("trace digest")
        with gzip.open(folder / name, "rb") as stream:
            for i, (line, record) in enumerate(zip(stream, traces, strict=True)):
                if line.rstrip() != record:
                    raise ValueError(f"difference from sealed result at {i}")
    ms = np.array(timings) * 1000
    result = dict(
        sequence=seq,
        frames=len(traces),
        warmup=10,
        setup_ms=setup * 1000,
        columns=["file_read", "camera", "lidar", "pose_fusion_risk", "total"],
        cold_ms=ms[0].tolist(),
        p50_p95_ms=np.percentile(ms[10:], [50, 95], axis=0).tolist(),
        warm_fps=1000 / ms[10:, -1].mean(),
        peak_rss_mib=getattr(memory, "peak_wset", memory.rss) / 2**20,
        memory_kind="peak working set" if hasattr(memory, "peak_wset") else "final rss",
        camera=digest(weights),
        library=digest(dll),
        matched_reference=bool(reference),
    )
    out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(result)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for arg in ["data", "weights", "dll", "out"]:
        p.add_argument(arg, type=Path)
    p.add_argument("--reference", type=Path)
    run(**vars(p.parse_args()))
