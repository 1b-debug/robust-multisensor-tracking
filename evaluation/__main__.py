"""Replay a development baseline or evaluate an existing frame stream."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from .baseline import run
from .metrics import evaluate


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("frames", type=Path, help="JSON Lines, one frame per line")
    parser.add_argument("labels", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--baseline-calibration",
        type=Path,
        help="run geometric LiDAR baseline before scoring",
    )
    parser.add_argument("--outage", nargs=2, type=float, action="append", default=[])
    args = parser.parse_args()
    records = [json.loads(line) for line in args.frames.read_text().splitlines()]
    sources = {"frames": args.frames, "labels": args.labels}
    if args.baseline_calibration:
        sources["calibration"] = args.baseline_calibration
        rows = args.baseline_calibration.read_text().splitlines()
        p2 = next((line for line in rows if line.startswith("P2:")), None)
        if p2 is None:
            parser.error("calibration has no P2")
        records = run(records, np.array(p2.split()[1:], float).reshape(3, 4))
    hashes = {k: hashlib.sha256(v.read_bytes()).hexdigest() for k, v in sources.items()}
    result = {
        name: evaluate(records, args.labels, name, outages=args.outage)
        for name in ("Car", "Pedestrian")
    }
    args.output.mkdir(parents=True, exist_ok=False)
    if args.baseline_calibration:
        with (args.output / "tracks.jsonl").open("x", encoding="utf8") as stream:
            for record in records:
                print(json.dumps(record, allow_nan=False), file=stream)
    result["input_sha256"] = hashes
    (args.output / "metrics.json").write_text(
        json.dumps(result, allow_nan=False), encoding="utf8"
    )
    for name in ("Car", "Pedestrian"):
        print(
            name,
            "2D / internal 3D HOTA",
            result[name]["2d"]["HOTA"],
            result[name]["3d"]["HOTA"],
        )


if __name__ == "__main__":
    main()
