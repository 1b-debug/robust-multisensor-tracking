"""Reconstruct the complete paired table and first registered failure from logs."""

import argparse
import csv
import gzip
import json
from pathlib import Path
from statistics import mean

from .verify import verify


def table(path: Path, rows: list[dict]) -> None:
    with path.open("x", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def timing_columns(r: dict) -> dict:
    record = {}
    for i, module in enumerate(("sensing_tracking", "planning")):
        record[module + "_cold_ms"] = r["cold_ms"][i]
        for j, key in enumerate(("p50", "p95")):
            record[module + "_" + key + "_ms"] = r["p50_p95_ms"][j][i]
    return record


def generate(run: Path, dest: Path) -> None:
    proof = verify(run)
    if proof["mode"] != "matrix":
        raise ValueError("requires a complete simulation matrix")
    comp = proof["comparison"]
    results = json.loads((run / "results.json").read_bytes())
    rows = []
    for key, r in results.items():
        scene, seed, method, condition = key.split("-")
        record = dict(scene=scene, seed=seed, method=method, condition=condition)
        record.update({k: v for k, v in r.items() if not isinstance(v, (dict, list))})
        record.update(timing_columns(r))
        for horizon, pred in r["predictions"].items():
            for k, value in pred.items():
                if isinstance(value, list):
                    for m, v in zip(("cv", "hold"), value, strict=True):
                        record[f"{k.split('_')[0]}_{m}_{horizon}s_m"] = v
                elif k.endswith("_cv_hold"):
                    for m in ("cv", "hold"):
                        record[f"{k.split('_')[0]}_{m}_{horizon}s_m"] = None
                else:
                    record[f"{k}_{horizon}s"] = value
        rows.append(record)
    dest.mkdir(parents=True, exist_ok=False)
    table(dest / "runs.csv", rows)
    table(dest / "paired.csv", comp["pairs"])
    if comp["failures"]:
        selected = comp["failures"][0]
    else:
        p = min(
            (p for p in comp["pairs"] if p["condition"] != "normal"),
            key=lambda p: p["separation_m"],
        )
        selected = f"{p['scene']}-{p['seed']}-QI-{p['condition']}"
    with gzip.open(run / (selected + ".jsonl.gz")) as stream:
        steps = [json.loads(line) for line in stream]
    table(
        dest / "case.csv",
        [
            dict(
                frame=r["frame"],
                seconds=r["t"],
                x=r["ego"][0],
                speed=r["ego"][3],
                other_y=r["actor"][1],
                risk=r["plan"]["risk"] is not None,
                fallback=r["plan"]["fallback"],
                target=r["plan"]["speed"],
                command=r["plan"]["accel"],
                integrated=r["clock"]["integrated_to"] is not None,
                clearance=r["separation"],
            )
            for r in steps
        ],
    )
    output = dict(
        contrast={k: v for k, v in comp.items() if k != "pairs"}, case=selected, groups={}
    )
    for method, condition in sorted({(r["method"], r["condition"]) for r in rows}):
        group = [r for r in rows if r["method"] == method and r["condition"] == condition]
        info = dict(
            n=len(group),
            completed=sum(r["completed"] for r in group),
            collisions=sum(r["collision"] for r in group),
            timeouts=sum(r["timeout"] for r in group),
        )
        for field in (
            "passage_s",
            "min_separation",
            "min_ttc",
            "rms_accel",
            "rms_jerk",
            "lateral_rmse",
            "stall_s",
        ):
            values = [r[field] for r in group if r[field] is not None]
            info[field] = dict(mean=mean(values) if values else None, n=len(values))
        output["groups"][method + "-" + condition] = info
    (dest / "summary.json").write_text(
        json.dumps(output, allow_nan=False, indent=2) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("dest", type=Path)
    generate(**vars(parser.parse_args()))
