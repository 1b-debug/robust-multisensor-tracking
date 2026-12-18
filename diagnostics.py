"""Post-hoc diagnostics. Never used to choose tracks, thresholds or checkpoints."""

from __future__ import annotations
from collections import Counter, defaultdict
import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from matrix import CONFIG, SPLIT, read, digest
from observation_cache import publish
from summarize import verified


def labels_for(path: Path, spec: dict) -> dict:
    if digest(path) != spec["sha256"]["label_02"]:
        raise ValueError("wrong labels")
    lookup = {}
    for line in path.read_text().splitlines():
        r = line.split()
        if r[2] in ("Car", "Pedestrian") and int(r[3]) == 0 and int(r[4]) <= 2:
            key = (r[2], int(r[0]), int(r[1]))
            if key in lookup:
                raise ValueError("duplicate ground truth")
            lookup[key] = int(r[4])
    return lookup


def occlusion(lookup: dict, category: str, report: dict) -> tuple:
    found = {(m["frame"], m["gt"]): m for m in report["matches"]}
    if len(found) != len(report["matches"]):
        raise ValueError("duplicate match")
    result = {}
    for level in (0, 1, 2):
        eligible = [(i, g) for (c, i, g), v in lookup.items() if c == category and v == level]
        matches = [found[k] for k in eligible if k in found]
        result[str(level)] = dict(
            n=len(eligible),
            matched=len(matches),
            coverage=len(matches) / len(eligible) if eligible else None,
            rmse=float(np.sqrt(np.mean([np.dot(m["error"], m["error"]) for m in matches])))
            if matches
            else None,
        )
    if sum(x["n"] for x in result.values()) != report["3d"]["gt"] or sum(
        x["matched"] for x in result.values()
    ) != len(found):
        raise ValueError("strata disagree with evaluation")
    return result, found


def innovations(rows) -> dict:
    prev = {}
    rejected = Counter()
    measures = defaultdict(list)
    consecutive = defaultdict(list)
    risk = Counter()
    ttcs = []
    for i, row in enumerate(rows):
        if row["frame"] != i:
            raise ValueError("nonconsecutive trace")
        signal = row["risk"]
        risk[signal["reason"] or "contact"] += 1
        if signal["ttc_s"] is not None:
            ttcs.append(signal["ttc_s"])
        nc = row["input"]["camera_count"]
        for u in row["updates"]:
            sensor = "camera" if u["obs"] < nc else "lidar"
            if not u["accepted"]:
                rejected[sensor] += 1
                continue
            key = (sensor, u["id"])
            e = u["residual"]
            if key in prev and prev[key][0] == i - 1:
                consecutive[sensor].append([prev[key][1], e])
            prev[key] = (i, e)
            measures[sensor].append([*e, u["nis"], u["scale"]])
    output = {}
    for sensor in ("camera", "lidar"):
        v = np.asarray(measures[sensor], dtype=float).reshape(-1, 5)
        z = np.asarray(consecutive[sensor], dtype=float).reshape(-1, 2, 3)
        if not np.isfinite(v).all():
            raise ValueError("nonfinite update")
        output[sensor] = dict(
            accepted=len(v),
            rejected=rejected[sensor],
            adjacent=len(z),
            lag_one=[
                float(np.corrcoef(z[:, :, j].T)[0, 1])
                if len(z) > 1 and np.std(z[:, :, j], axis=0).min() > 0
                else None
                for j in range(3)
            ],
            residual_bias_world_m=v[:, :3].mean(axis=0).tolist() if len(v) else None,
            mean_nis=float(v[:, 3].mean()) if len(v) else None,
            nis_above_95=int((v[:, 3] > 7.814727903251179).sum()),
            scale_p05_p50_p95=np.percentile(v[:, 4], [5, 50, 95]).tolist() if len(v) else None,
        )
    output["risk"] = dict(counts=dict(risk), min_ttc_s=min(ttcs, default=None))
    return output


def artifact(folder: Path, r: dict, name: str):
    (path,) = [folder / p for p in r["hashes"] if Path(p).name == name]
    return gzip.open(path, "rt")


def inspect(root: Path, labels: Path, partition: str, pilot: bool = False) -> dict:
    if pilot and partition != "development":
        raise ValueError("pilot only on development")
    cfg = read(CONFIG)
    specs = [s for s in read(SPLIT) if s["split"] == partition]
    if pilot:
        specs = specs[:1]
    output = {}
    first = {}
    for spec in specs:
        seq = spec["sequence"]
        lookup = labels_for(labels / (seq + ".txt"), spec)
        folder = root / partition / seq
        trials = {}
        matches = {}
        for condition in ["clean", "joint"] if pilot else cfg["primary"] + cfg["additional"]:
            for method in ("F", "QI"):
                path = folder / condition / method
                r = verified(path, seq, condition, method, partition)
                with artifact(path, r, "tracks.jsonl.gz") as stream:
                    result = innovations(json.loads(line) for line in stream)
                if sum(result["risk"]["counts"].values()) != spec["frames"]:
                    raise ValueError("frame coverage")
                for category in ("Car", "Pedestrian"):
                    with artifact(path, r, category + ".json.gz") as stream:
                        report = json.load(stream)
                    result[category], found = occlusion(lookup, category, report)
                    if condition == "joint" and category == "Car":
                        matches[method] = found
                trials[f"{condition}-{method}"] = result
        output[seq] = trials
        for _, i, g in sorted(k for k in lookup if k[0] == "Car"):
            a, b = (matches[m].get((i, g)) for m in ("F", "QI"))
            if (a is None) != (b is None):
                first.setdefault("different", dict(sequence=seq, frame=i, gt=g, F=a, QI=b))
            if a is None and b is None:
                first.setdefault("both_missing", dict(sequence=seq, frame=i, gt=g))
        print(seq, "verified", len(trials), flush=True)
    return dict(
        partition=partition,
        sequences=output,
        case=first.get("different", first.get("both_missing")),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("root", "labels", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    publish(
        args.out,
        inspect(args.root, args.labels, "development" if args.pilot else "evaluation", args.pilot),
    )
