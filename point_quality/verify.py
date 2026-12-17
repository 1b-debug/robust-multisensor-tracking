"""Check the pilot interruption and independently recompute development metrics."""

import argparse
import json
from pathlib import Path

import numpy as np

from .prepare import digest, verified
from .train import atomic, report


def history(path: Path) -> list:
    return [
        [row for row in map(json.loads, p.read_text().splitlines()) if "step" in row]
        for p in sorted(path.glob("attempt-*.jsonl"))
    ]


def replay(root: Path, run: str) -> dict:
    out = root / run
    result = json.loads((out / "results.json").read_text())
    pointer = json.loads((out / "latest.json").read_text())
    if digest(out / pointer["name"]) != pointer["sha256"]:
        raise ValueError("Checkpoint digest")
    if (
        digest(out / "quality.npz") != result["model_sha256"]
        or digest(out / "dev.npy") != result["predictions_sha256"]
    ):
        raise ValueError("Export digest")
    with np.load(verified(root / "cache", "0000")) as data:
        rows = data["rows"]
    if (
        report(rows, np.load(out / "dev.npy")) != result["learned"]
        or report(rows, rows[:, 3]) != result["geometry"]
    ):
        raise ValueError("Metric mismatch")
    return result


def check(root: Path, suffix: str) -> dict:
    a, b = [f"pilot-{name}-{suffix}" for name in ("resume", "reference")]
    first, resumed = history(root / a)
    (reference,) = history(root / b)
    start = resumed[0]["step"] - 1
    if not (
        0 < start < len(first) < len(reference)
        and first == reference[: len(first)]
        and resumed == reference[start:]
    ):
        raise ValueError("Pilot streams diverge")
    ra, rb = replay(root, a), replay(root, b)
    for key in ("steps", "model_sha256", "predictions_sha256", "learned", "geometry"):
        if ra[key] != rb[key]:
            raise ValueError(key)
    return {
        "interrupted_step": len(first),
        "boundary": start,
        "repeated_steps": len(first) - start,
        "first_restored": resumed[0],
        "effective_updates": len(reference),
        "model_sha256": ra["model_sha256"],
        "loss_lr_samples_augmentations_exact": True,
        "prediction_sha256": ra["predictions_sha256"],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("suffix")
    args = parser.parse_args()
    results = check(args.root, args.suffix)
    print(results)
    target = args.root / f"resume-audit-{args.suffix}.json"
    if not target.exists():
        atomic(target, results)
    elif json.loads(target.read_text()) != results:
        raise ValueError("Previous audit differs")
