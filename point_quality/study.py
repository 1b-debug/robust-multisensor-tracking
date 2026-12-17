"""Run the reviewed PointNet protocol in fixed order, with terminal receipt checks."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

from .prepare import DEV, TRAIN, digest, verified
from .train import atomic, now
from .verify import check, history, replay


def execute(root: Path, name: str, command: list[str]) -> None:
    prefix = root / f"{name}.log"
    if prefix.exists():
        raise FileExistsError(f"Retained prior attempt at {prefix}, use a distinct name")
    record = {"started": now(), "command": ["python", "-m", *command]}
    with prefix.open("x") as stream:
        result = subprocess.run(
            [sys.executable, "-u", "-m", *command],
            stdout=stream,
            stderr=subprocess.STDOUT,
            check=False,
        )
    record.update(ended=now(), exit_code=result.returncode, log_sha256=digest(prefix))
    atomic(root / f"{name}.status.json", record)
    if result.returncode:
        raise RuntimeError(f"Failed: {prefix.name}")
    print(name, "finished", flush=True)


def audit(root: Path) -> dict:
    results = {}
    streams = set()
    for seed in [17, 29, 43]:
        name = f"pointnet-v1-s{seed}"
        out = root / name
        manifest = json.loads((out / "manifest.json").read_bytes())
        if (
            manifest["train"] != list(TRAIN)
            or manifest["dev"] != DEV
            or manifest["seed"] != seed
            or manifest["epochs"] != 12
        ):
            raise ValueError("Training protocol mismatch")
        for seq in [*TRAIN, DEV]:
            if digest(verified(root / "cache", seq)) != manifest["cache"][seq]:
                raise ValueError("Changed cache")
        rows = []
        for segment in history(out):
            if segment:
                rows = rows[: segment[0]["step"] - 1] + segment
        result = replay(root, name)
        if [r["step"] for r in rows] != list(range(1, result["steps"] + 1)) or result[
            "steps"
        ] != 12 * ((result["n"] + 255) // 256):
            raise ValueError("Incomplete effective updates")
        streams.add((rows[0]["index"], rows[0]["aug"], manifest["initial"]))
        result["first"] = rows[0]
        result["source"] = manifest["source"]
        results[str(seed)] = result
    if any(len({stream[i] for stream in streams}) != 3 for i in range(3)):
        raise ValueError("Identical random stream")
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("mode", choices=("pilot", "full", "audit"))
    args = parser.parse_args()
    root = args.root
    if args.mode == "pilot":
        resume = [
            "point_quality.train",
            str(root / "cache"),
            str(root / "pilot-resume-02"),
            "--seed",
            "17",
            "--pilot",
        ]
        execute(root, "pilot-stop-02", [*resume, "--interrupt", "110"])
        execute(root, "pilot-restart-02", [*resume, "--resume"])
        execute(
            root, "pilot-reference-02", [*resume[:2], str(root / "pilot-reference-02"), *resume[3:]]
        )
        atomic(root / "resume-audit-02.json", check(root, "02"))
        return
    if args.mode == "full":
        if check(root, "02") != json.loads((root / "resume-audit-02.json").read_bytes()):
            raise ValueError("Recheck interrupted pilot")
        for seq in (DEV, *TRAIN):
            verified(root / "cache", seq)
        for seed in (17, 29, 43):
            name = f"pointnet-v1-s{seed}"
            out = root / name
            if (out / "results.json").exists():
                replay(root, name)
                continue
            command = ["point_quality.train", str(root / "cache"), str(out), "--seed", str(seed)]
            if out.exists():
                if not (out / "latest.json").exists():
                    raise RuntimeError("No valid parent. Inspect previous attempt.")
                command.append("--resume")
                name += f"-resume{len(list(out.glob('attempt-*.jsonl')))}"
            execute(root, name, command)
    results = audit(root)
    path = root / "paired.json"
    if path.exists():
        if json.loads(path.read_bytes()) != results:
            raise ValueError("Reconstruction differs")
    else:
        atomic(path, results)
    print("Verified", list(results), flush=True)


if __name__ == "__main__":
    main()
