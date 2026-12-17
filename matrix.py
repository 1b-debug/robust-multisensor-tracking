"""Run the registered local KITTI study with separate sensor and metric environments."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import datetime
from hashlib import file_digest
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
COCO = ROOT.parent / "coco2017-scratch-detector"
CONFIG = ROOT / "configs/tracking-v1.json"
SPLIT = ROOT / "configs/split.json"


def read(path: Path):
    return json.loads(path.read_bytes())


def digest(path: Path) -> str:
    with path.open("rb") as file:
        return file_digest(file, "sha256").hexdigest()


@contextmanager
def exclusive(path: Path):
    with path.open("a+b") as f:
        f.seek(0)
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def plan(config: dict) -> list:
    jobs = []
    seen = set()
    for group in config["matrix"]:
        conditions = group["conditions"]
        if conditions == "all":
            conditions = config["primary"] + config["additional"]
        for condition in conditions:
            for method in group["methods"]:
                if (condition, method) in seen:
                    raise ValueError("duplicate matrix entry")
                seen.add((condition, method))
        jobs.append((conditions, group["methods"]))
    if len(seen) != 105:
        raise ValueError("incomplete matrix")
    return jobs


def source_hashes() -> dict:
    files = [
        CONFIG,
        SPLIT,
        ROOT / "docs/tracking-v1.md",
        COCO / "detector.py",
        ROOT.parent / "mot17-kalman-tracker/lifecycle.py",
        ROOT / "point_quality/__init__.py",
        ROOT / "contracts/__init__.py",
        *sorted((ROOT.parent / "robotics-state-estimation/robotics_estimation").glob("*.py")),
    ]
    files.extend(
        ROOT / f"{name}.py"
        for name in [
            "study",
            "geometry",
            "sensors",
            "fusion",
            "matrix",
            "observation_cache",
            "evaluation/metrics",
            "evaluation/overlap",
        ]
    )
    return {p.relative_to(ROOT.parent).as_posix(): digest(p) for p in files}


def checked(args: argparse.Namespace) -> dict:
    cfg = read(CONFIG)
    if digest(SPLIT) != cfg["split_sha256"] or digest(args.camera) != cfg["camera_sha256"]:
        raise ValueError("wrong split or camera checkpoint")
    points = {}
    for seed in cfg["point_seeds"]:
        name = f"pointnet-v1-s{seed}"
        model = args.points / name / "quality.npz"
        points[name] = digest(model)
        proof = read(args.points / "paired.json")[str(seed)]
        if proof["model_sha256"] != points[name] or proof["exit_code"] or proof["steps"] != 3432:
            raise ValueError("point checkpoint mismatch")
    return dict(
        files=source_hashes(),
        camera=digest(args.camera),
        points=points,
        library=digest(args.library),
        partition=args.partition,
    )


def run(args: argparse.Namespace) -> None:
    cfg = read(CONFIG)
    inputs = checked(args)
    groups = plan(cfg)
    seqs = [r["sequence"] for r in read(SPLIT) if r["split"] == args.partition]
    if args.pilot:
        if args.partition != "development":
            raise ValueError("pilot is development only")
        seqs = ["0000"]
        groups = [(["clean", "joint"], ["F", "QI"])]
    out = args.out
    out.mkdir(exist_ok=True, parents=True)
    env = dict(
        os.environ,
        PYTHONPATH=str(COCO),
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        ROBOTICS_ESTIMATION_LIB=str(args.library),
    )
    record = out / "inputs.json"

    def launch(interpreter, argv, tag):
        if shutil.disk_usage(out).free < 60 * 2**30 or checked(args) != inputs:
            raise RuntimeError("disk reserve or identity change")
        log = out / f"{tag}-{time.time_ns()}.log"
        print(datetime.now().astimezone().isoformat(), "start", log.name, flush=True)
        with log.open("x") as stream:
            subprocess.run(
                [interpreter, "-u", *argv],
                cwd=ROOT,
                env=env,
                stdout=stream,
                stderr=subprocess.STDOUT,
                check=True,
            )
        if checked(args) != inputs:
            raise RuntimeError("code changed during run")
        print(
            datetime.now().astimezone().isoformat(), "verified process exit", log.name, flush=True
        )

    def track(folder, seq, index, conditions, methods):
        launch(
            args.metrics,
            [
                "study.py",
                folder,
                args.data,
                out / "runs",
                "--partition",
                args.partition,
                "--backend",
                "cpp",
                "--conditions",
                *conditions,
                "--methods",
                *methods,
            ],
            f"track-{seq}-{index}",
        )
        for cond in conditions:
            for method in methods:
                p = out / "runs" / args.partition / seq / cond / method / "result.json"
                result = read(p)
                if (
                    result["key"]["cache"] != digest(folder / "complete.json")
                    or len(result["hashes"]) != 3
                ):
                    raise ValueError("incomplete tracking receipt")
                for file, sha in result["hashes"].items():
                    if digest(p.parent / file) != sha:
                        raise ValueError("result checksum mismatch")

    with exclusive(out / "matrix.lock"):
        if record.exists():
            if read(record) != inputs:
                raise ValueError("previous inputs differ")
        else:
            with record.open("x") as file:
                json.dump(inputs, file, indent=2)
        pending = []
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            for seq in seqs:
                for job in pending:
                    if job.done():
                        job.result()
                models = [args.points / k / "quality.npz" for k in inputs["points"]]
                launch(
                    sys.executable,
                    [
                        "observation_cache.py",
                        args.data,
                        out / "cache",
                        args.camera,
                        "--point-models",
                        *models,
                        "--seq",
                        seq,
                        "--partition",
                        args.partition,
                        "--seed",
                        str(cfg["seed"]),
                    ],
                    "cache-" + seq,
                )
                (complete,) = (out / "cache" / args.partition / seq).glob("*/complete.json")
                folder = complete.parent
                recipe = read(folder / "recipe.json")
                if (
                    recipe["point_models"] != inputs["points"]
                    or recipe["weights"] != inputs["camera"]
                ):
                    raise ValueError("cache model mismatch")
                for i, (conditions, methods) in enumerate(groups):
                    pending.append(pool.submit(track, folder, seq, i, conditions, methods))
            for job in pending:
                job.result()
        count = sum(len(c) * len(m) for c, m in groups) * len(seqs)
        if len(list((out / "runs" / args.partition).glob("*/*/*/result.json"))) != count:
            raise ValueError("incomplete or unexpected run set")
        print("verified", count, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("data", "camera", "points", "library", "metrics", "out"):
        parser.add_argument(name, type=lambda s: Path(s).resolve())
    parser.add_argument("--partition", choices=["evaluation", "development"], default="development")
    parser.add_argument("--workers", type=int, choices=[1, 2, 3, 4], default=2)
    parser.add_argument("--pilot", action="store_true")
    run(parser.parse_args())
