"""Evaluate the fixed proposal-quality protocol. Uses annotations only for scoring."""

from collections import defaultdict
import argparse
import json
from pathlib import Path

import numpy as np

from observation_cache import read_sequence, SPLIT, sha, publish
from sensors import Observation
from .prepare import parse, classify
from .train import metrics


def summarize(rows: list) -> dict:
    out = {}
    for category in ("all", "Car", "Pedestrian"):
        sample = [r[1:] for r in rows if category == "all" or r[0] == category]
        values = np.asarray(sample, dtype=np.float64).reshape(-1, 5)
        out[category] = {
            name: metrics(values[:, 0], values[:, i])
            for i, name in enumerate(("geometry", "17", "29", "43"), 1)
        }
    return out


def score(cache: Path, labels: Path, partition: str) -> dict:
    specs = [r for r in json.loads(SPLIT.read_bytes()) if r["split"] == partition]
    out = {"sequences": {}, "pooled": {}}
    pooled = defaultdict(list)
    for spec in specs:
        seq = spec["sequence"]
        (receipt,) = (cache / partition / seq).glob("*/complete.json")
        folder = receipt.parent
        raw = (labels / f"{seq}.txt").read_bytes()
        if sha(raw) != spec["sha256"]["label_02"]:
            raise ValueError("label digest")
        byframe = defaultdict(list)
        for line in raw.decode().splitlines():
            row = line.split()
            byframe[int(row[0])].append(row)
        groups = defaultdict(list)
        count = 0
        for frame in read_sequence(folder):
            count += 1
            targets, ignore = parse(byframe[frame["frame"]])
            h, w = frame["camera"]["1.0"]["shape"][:2]
            for level, packet in frame["lidar"].items():
                rows = groups[level]
                for idx, record in enumerate(packet["observations"]):
                    o = Observation(**record)
                    label = classify(o, targets, ignore, w, h)
                    if label >= 0:
                        rows.append(
                            [
                                o.category,
                                label,
                                o.quality,
                                *[packet["scores"][f"pointnet-v1-s{s}"][idx] for s in [17, 29, 43]],
                            ]
                        )
        if count != spec["frames"] or set(groups) != {"1.0", "0.5", "0.25"}:
            raise ValueError("incomplete sensor record")
        out["sequences"][seq] = {
            "cache": sha(receipt.read_bytes()),
            "results": {k: summarize(v) for k, v in groups.items()},
        }
        for k, v in groups.items():
            pooled[k].extend(v)
    out["pooled"] = {k: summarize(v) for k, v in pooled.items()}
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("cache", type=Path)
    parser.add_argument("labels", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--partition", choices=["development", "evaluation"], default="development")
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    publish(args.out, score(args.cache, args.labels, args.partition))
