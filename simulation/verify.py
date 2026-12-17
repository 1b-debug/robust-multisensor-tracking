"""Recompute all metrics from trajectories and independently check stored sensor arrays."""

import argparse
import gzip
import hashlib
import json
import statistics
from pathlib import Path
from .__main__ import sha
import numpy as np
from .loop import compare, summary, actor_at, Vehicle, safety, DT, plan


def check(value, reason):
    if not value:
        raise ValueError(reason)


def verify_rows(rows, scene):
    check(len(rows) > 6, "short episode")
    for i, row in enumerate(rows):
        check(row["frame"] == i and row["t"] == round(i * DT, 1), "clock drift")
        check(row["actor"] == actor_at(scene, row["t"]), "actor differs")
        ego = Vehicle(*row["ego"][:3])
        speed = row["ego"][3]
        check(safety(ego, speed, row["actor"]) == (row["separation"], row["ttc"]), "geometry")
        check(plan(ego, speed, row["tracks"]) == row["plan"], "planner mismatch")
        if i + 1 < len(rows):
            v = speed + DT * row["applied"]
            next_ego = ego.step(row["plan"]["steer"], (speed + v) / 2, 2.7, DT)
            np.testing.assert_allclose(
                rows[i + 1]["ego"], [next_ego.x, next_ego.y, next_ego.yaw, v], rtol=0, atol=1e-10
            )


def matrix(results):
    pairs = []
    for scene in ("brake", "merge"):
        for seed in (101, 202, 303):
            for condition in ("normal", "outage", "joint", "occlusion"):
                a, b = [results[f"{scene}-{seed}-{method}-{condition}"] for method in ("F", "QI")]
                pairs.append(
                    dict(
                        scene=scene,
                        seed=seed,
                        condition=condition,
                        separation_m=b["min_separation"] - a["min_separation"],
                        collision=b["collision"] - a["collision"],
                        timeout=b["timeout"] - a["timeout"],
                        passage_s=b["duration"] - a["duration"]
                        if a["completed"] and b["completed"]
                        else None,
                    )
                )

    def aggregate(items):
        passage = [x["passage_s"] for x in items if x["passage_s"] is not None]
        return dict(
            n=len(items),
            delta_m=statistics.mean(x["separation_m"] for x in items),
            extra_collisions=sum(x["collision"] for x in items),
            extra_timeouts=sum(x["timeout"] for x in items),
            common_completions=len(passage),
            delta_s=statistics.mean(passage) if passage else None,
        )

    normal = aggregate([x for x in pairs if x["condition"] == "normal"])
    degraded = aggregate([x for x in pairs if x["condition"] != "normal"])
    supported = (
        degraded["delta_m"] >= 0.25
        and normal["delta_m"] >= -0.25
        and all(
            x["extra_collisions"] <= 0
            and x["extra_timeouts"] <= 0
            and x["delta_s"] is not None
            and x["delta_s"] <= 0.5
            for x in (normal, degraded)
        )
    )
    failures = [k for k, v in results.items() if not v["completed"]]
    return dict(
        pairs=pairs, normal=normal, degraded=degraded, supported=supported, failures=failures
    )


def verify(out):
    def read(name):
        return json.loads((out / (name + ".json")).read_text())

    status, manifest, results = map(read, ("status", "manifest", "results"))
    for name in ("manifest", "results"):
        check(status[name] == sha(out / (name + ".json")), name + " hash mismatch")
    mode = manifest["mode"]
    count = {"demo": 1, "raw-scenes": 2, "audit": 3, "matrix": 78}[mode]
    check(len(results) == status["runs"] == count, "incomplete set")
    if mode == "matrix":
        check(manifest["raw"] is None, "matrix must use box observations")
        expected = {
            f"{scene}-{seed}-{method}-{condition}"
            for scene in ("brake", "merge")
            for seed in (101, 202, 303)
            for method in ("O", "V", "F", "QI")
            for condition in ("normal", "outage", "joint", "occlusion")
            if method != "O" or condition == "normal"
        }
        check(expected == results.keys(), "missing cell")
    audit = {}
    for name, result in results.items():
        path = out / (name + ".jsonl.gz")
        check(result["sha"] == sha(path), "changed trajectory")
        with gzip.open(path, "rt") as stream:
            rows = [json.loads(line) for line in stream]
        verify_rows(rows, "merge" if name.startswith("merge") else "brake")
        check(dict(summary(rows), sha=result["sha"]) == result, "summary mismatch")
        if mode == "audit":
            audit[name] = rows
            if manifest["raw"]:
                for row in rows:
                    with np.load(
                        out / name / f"{row['frame']:04}.npz", allow_pickle=False
                    ) as archive:
                        hashes = [
                            hashlib.sha256(archive[key].tobytes()).hexdigest()
                            for key in ("left", "right", "points")
                        ]
                    check(hashes == row["hashes"], "changed sensor array")
        else:
            check(
                sum(result[k] for k in ("completed", "collision", "timeout")) == 1,
                "missing exit reason",
            )
    if mode == "audit":
        for case in ("impulse", "disconnected"):
            delta = compare(audit["reference"], audit[case], 16)
            check(
                delta == read("delta-" + case) and delta["passed"] == (case == "impulse"),
                "feedback audit",
            )
        support = {
            s: sum(
                1
                for r in audit["reference"]
                for tr in r["tracks"]
                if tr["status"] == "confirmed"
                and r["plan"]["risk"]
                and r["plan"]["risk"]["id"] == tr["id"]
                and any(r["obs"][i]["sensor"] == s for i in tr["support"])
            )
            for s in ("camera", "lidar")
        }
        check(support == read("support") and min(support.values()) > 0, "support mismatch")
    return dict(verified=count, mode=mode, comparison=matrix(results) if mode == "matrix" else None)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    print(json.dumps(verify(parser.parse_args().output), indent=2, allow_nan=False))
