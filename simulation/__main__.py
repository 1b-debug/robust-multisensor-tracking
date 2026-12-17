"""Run a self-contained demonstration, feedback audit or preregistered matrix."""

import argparse
import gzip
import hashlib
import json
import os
import platform
import sys
import subprocess
from pathlib import Path
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
for sibling in (
    "robotics-state-estimation",
    "mot17-kalman-tracker",
    "vehicle-path-tracking",
    "coco2017-scratch-detector",
):
    sys.path.insert(0, str(ROOT.parent / sibling))
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dump(path, value):
    temp = path.with_suffix(".writing")
    temp.write_text(json.dumps(value, allow_nan=False, indent=2))
    temp.replace(path)


def record(out, key, rows):
    from .loop import summary

    path = out / f"{key}.jsonl.gz"
    with gzip.open(path, "xt", compresslevel=3) as f:
        for row in rows:
            print(json.dumps(row, allow_nan=False), file=f)
    return dict(summary(rows), sha=sha(path))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["demo", "audit", "matrix", "raw-scenes"])
    parser.add_argument("output", type=Path)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--texture", type=Path)
    args = parser.parse_args()
    if args.mode == "matrix" and (args.weights or args.texture):
        parser.error("the registered matrix accepts box observations only")
    if bool(args.weights) != bool(args.texture):
        parser.error("Supply weights and texture together")
    if args.mode == "raw-scenes" and not args.weights:
        parser.error("raw scenes require image and model inputs")
    import cv2
    import numpy as np
    import psutil

    p = psutil.Process()
    if hasattr(p, "cpu_affinity"):
        p.cpu_affinity(p.cpu_affinity()[:3])
    cv2.setNumThreads(1)
    from .loop import run, compare
    from .render import Raw, CAL

    raw = Raw(args.weights, args.texture) if args.weights else None
    out = args.output
    out.mkdir(parents=True, exist_ok=False)

    def revision(folder):
        r = subprocess.run(["git", "rev-parse", "HEAD"], cwd=folder, capture_output=True, text=True)
        return r.stdout.strip() if not r.returncode else "unversioned"

    paths = [
        *Path(__file__).parent.glob("*.py"),
        ROOT / "fusion.py",
        ROOT / "sensors.py",
        ROOT / "geometry.py",
        ROOT.parent / "vehicle-path-tracking/control.py",
        ROOT.parent / "mot17-kalman-tracker/lifecycle.py",
        ROOT.parent / "robotics-state-estimation/robotics_estimation/__init__.py",
    ]
    if raw:
        paths.append(ROOT.parent / "coco2017-scratch-detector/detector.py")
    manifest = dict(
        id=out.name,
        started=datetime.now(timezone.utc).isoformat(),
        mode=args.mode,
        python=platform.python_version(),
        opencv=cv2.__version__,
        numpy=np.__version__,
        cpu=platform.processor() or os.environ.get("PROCESSOR_IDENTIFIER", "unknown"),
        affinity=p.cpu_affinity() if hasattr(p, "cpu_affinity") else None,
        source={str(p.relative_to(ROOT.parent).as_posix()): sha(p) for p in paths},
        repositories={
            folder.name: revision(folder)
            for folder in {
                ROOT,
                *[ROOT.parent / part.relative_to(ROOT.parent).parts[0] for part in paths],
            }
        },
        calibration=CAL.digest,
        raw=raw.hashes if raw else None,
    )
    dump(out / "manifest.json", manifest)
    results = {}
    if args.mode == "audit":
        cases = {}
        for name in ("reference", "impulse", "disconnected"):
            directory = out / name if raw else None
            if directory:
                directory.mkdir()
            cases[name] = run(
                "brake",
                "F",
                "normal",
                700,
                raw,
                intervene=None if name == "reference" else 16,
                disconnected=cases.get("reference") if name == "disconnected" else None,
                limit=30,
                save_raw=directory,
            )
            results[name] = record(out, name, cases[name])
            print(name, results[name], flush=True)
        base = cases["reference"]
        for name in ("impulse", "disconnected"):
            audit = compare(base, cases[name], 16)
            dump(out / f"delta-{name}.json", audit)
            if audit["passed"] != (name == "impulse"):
                raise RuntimeError("intervention or negative control failed")
        support = {
            s: sum(
                1
                for r in base
                for tr in r["tracks"]
                if tr["status"] == "confirmed"
                and r["plan"]["risk"]
                and r["plan"]["risk"]["id"] == tr["id"]
                and any(r["obs"][i]["sensor"] == s for i in tr["support"])
            )
            for s in ("camera", "lidar")
        }
        if min(support.values()) == 0:
            raise RuntimeError(f"missing detection-to-control evidence: {support}")
        dump(out / "support.json", support)
    else:
        scenes = ["brake", "merge"] if args.mode in ("matrix", "raw-scenes") else ["brake"]
        seeds = [101, 202, 303] if args.mode == "matrix" else [700]
        methods = ["O", "V", "F", "QI"] if args.mode == "matrix" else ["QI"]
        conditions = (
            ["normal", "outage", "joint", "occlusion"] if args.mode == "matrix" else ["normal"]
        )
        for scene in scenes:
            for seed in seeds:
                for method in methods:
                    for condition in conditions:
                        if method == "O" and condition != "normal":
                            continue
                        name = f"{scene}-{seed}-{method}-{condition}"
                        rows = run(scene, method, condition, seed, raw)
                        results[name] = record(out, name, rows)
                        dump(out / "results.json", results)
                        print(
                            name,
                            results[name]["min_separation"],
                            results[name]["completed"],
                            flush=True,
                        )
    dump(out / "results.json", results)
    dump(
        out / "status.json",
        dict(
            finished=datetime.now(timezone.utc).isoformat(),
            runs=len(results),
            results=sha(out / "results.json"),
            manifest=sha(out / "manifest.json"),
        ),
    )


if __name__ == "__main__":
    main()
