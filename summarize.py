"""Rebuild paired tracking tables from per-class scores and check their provenance."""

from __future__ import annotations

import argparse
import csv
import gzip
import json
from pathlib import Path
from statistics import mean

import numpy as np

from matrix import CONFIG, SPLIT, digest, plan, read


def resample(values: dict, blocks: dict, seed: int, draws: int) -> dict:
    """Equal weight per sequence within each resampled multiset of blocks."""
    labels = sorted(set(blocks.values()))
    sums = np.zeros(len(labels))
    counts = np.zeros(len(labels))
    for k, value in values.items():
        i = labels.index(blocks[k])
        sums[i] += value
        counts[i] += 1
    indices = np.random.default_rng(seed).integers(0, len(labels), (draws, len(labels)))
    n = counts[indices].sum(axis=1)
    valid = n > 0
    delta = sums[indices].sum(axis=1)[valid] / n[valid]
    return dict(
        sequences=values,
        mean=mean(values.values()) if values else None,
        blocks=len(labels),
        nonempty_blocks=int((counts > 0).sum()),
        positive=sum(x > 0 for x in values.values()),
        empty_draws=int((~valid).sum()),
        ci95=np.percentile(delta, [2.5, 97.5]).tolist() if len(delta) else None,
    )


def verified(path: Path, seq: str, condition: str, method: str, partition: str) -> dict:
    record = read(path / "result.json")
    key = record["key"]
    if (key["sequence"], key["condition"], key["method"], key["partition"]) != (
        seq,
        condition,
        method,
        partition,
    ):
        raise ValueError("unexpected result identity")
    expected = {"Car.json.gz", "Pedestrian.json.gz", "tracks.jsonl.gz"}
    items = record["hashes"]
    if len(items) != 3 or {Path(k).name for k in items} != expected:
        raise ValueError("missing evidence")
    for k, checksum in items.items():
        artifact = path / k
        if not artifact.resolve().is_relative_to(path.resolve()) or digest(artifact) != checksum:
            raise ValueError("artifact mismatch")
        if artifact.name == "tracks.jsonl.gz":
            continue
        with gzip.open(artifact, "rt") as f:
            full = json.load(f)
        category = artifact.name.split(".")[0]
        if record["summary"][category] != {
            name: full[name] for name in ("2d", "3d", "diagnostics")
        }:
            raise ValueError("summary differs from compressed scores")
    return record


def events(index: dict, method: str, condition: str, cat: str) -> dict:
    return {
        (seq, e["start"], e["gt"]): e
        for (seq, c, m), r in index.items()
        if c == condition and m == method
        for e in r["summary"][cat]["diagnostics"]["recovery"]
    }


def recovery(index: dict, cat: str, condition: str) -> dict:
    left, right = (events(index, m, condition, cat) for m in ("F", "F24"))
    keys = sorted(left.keys() & right.keys())

    def stats(group):
        delays = [group[k]["recovered_s"] for k in keys if group[k]["recovered_s"] is not None]
        return dict(
            eligible=len(group),
            common=len(keys),
            unrecovered=len(keys) - len(delays),
            rate=len(delays) / len(keys) if keys else None,
            wrong_first=sum(group[k]["wrong_first"] for k in keys),
            delay_s=mean(delays) if delays else None,
        )

    a, b = stats(left), stats(right)
    return dict(F=a, F24=b, gain=b["rate"] - a["rate"] if keys else None)


def contrasts(index: dict, cat: str, blocks: dict, cfg: dict) -> dict:
    def delta(new, old, conditions):
        values = {}
        for seq in blocks:
            ds = []
            for c in conditions:
                a, b = [index[seq, c, m]["summary"][cat]["3d"] for m in [new, old]]
                if a["gt"] != b["gt"]:
                    raise ValueError("paired denominator mismatch")
                if a["gt"]:
                    ds.append(a["HOTA"] - b["HOTA"])
            if ds:
                values[seq] = mean(ds)
        return resample(values, blocks, **cfg["bootstrap"])

    primary = cfg["primary"]
    base = {
        f"{n}-{o}": delta(n, o, primary)
        for n, o in [("QI", "F"), ("Q", "F"), ("I", "F"), ("QI", "Q"), ("QI", "I")]
    }
    per = {c: delta("QI", "F", [c]) for c in [*primary, *cfg["additional"]]}
    p = base["QI-F"]
    clean = per["clean"]["mean"]
    limits = cfg["criteria"]
    joint = [c for c in ("clean", "half", "sparse", "joint")]
    point = {m: delta(m, "QI", joint) for m in ["QP17", "QP29", "QP43", "screen17"]}
    vals = [point["QP" + str(s)]["mean"] for s in cfg["point_seeds"]]
    gaps = {c: recovery(index, cat, c) for c in ["both5", "both10", "both20"]}
    gap = gaps["both20"]
    support = None
    if cat == "Car":
        support = dict(
            H1=p["mean"] >= limits["benefit"]
            and p["ci95"][0] > 0
            and p["positive"] * 2 > len(p["sequences"])
            and clean >= limits["clean_floor"],
            H2=min(base["QI-Q"]["mean"], base["QI-I"]["mean"]) >= limits["complement"],
            H3=gap["F"]["common"] >= 10
            and gap["gain"] >= limits["recovery_rate_gain"]
            and gap["F24"]["wrong_first"] <= gap["F"]["wrong_first"],
            learned_tracking=min(vals) > 0 and mean(vals) >= limits["benefit"],
        )
    return dict(
        primary=base,
        condition=per,
        recovery=gaps,
        point=point,
        supported=support,
        fixed_gate=delta("QIfix", "Ffix", ["clean", "dark", "half", "sparse", "joint"]),
        single_birth=delta("QIsingle", "Fsingle", ["clean", "joint"]),
    )


def flatten(seq, condition, method, record, category):
    result = record["summary"][category]
    d = result["diagnostics"]
    row = dict(
        sequence=seq,
        condition=condition,
        method=method,
        category=category,
        cache=record["key"]["cache"],
    )
    for dimension in ("2d", "3d"):
        for k, v in result[dimension].items():
            if k != "HOTA_by_alpha":
                row[dimension + "_" + k] = v
    for k, v in d.items():
        if k not in ("forecast", "xyz_rmse_m", "recovery"):
            row[k] = v
    for i, c in enumerate("xyz"):
        row[c + "_rmse_m"] = d["xyz_rmse_m"][i] if d["xyz_rmse_m"] is not None else None
    for h, scores in d["forecast"].items():
        for k, v in scores.items():
            row[h + "s_" + k] = v
    row["recovery_n"] = len(d["recovery"])
    row["p50_ms"], row["p95_ms"] = record["timing"]["ms"]
    row["fps"] = record["timing"]["fps"]
    return row


def summarize(root: Path, dest: Path) -> None:
    cfg = read(CONFIG)
    if digest(SPLIT) != cfg["split_sha256"]:
        raise ValueError("changed split")
    blocks = {r["sequence"]: r["group"] for r in read(SPLIT) if r["split"] == "evaluation"}
    partition = "evaluation"
    inputs = read(root / "inputs.json")
    if inputs["partition"] != partition or inputs["camera"] != cfg["camera_sha256"]:
        raise ValueError("wrong study inputs")
    index = {}
    source = None
    for seq in blocks:
        (complete,) = (root / "cache" / partition / seq).glob("*/complete.json")
        signature = digest(complete)
        for conditions, methods in plan(cfg):
            for c in conditions:
                for m in methods:
                    r = verified(root / "runs" / partition / seq / c / m, seq, c, m, partition)
                    key = r["key"]
                    if source is None:
                        source = key["source"]
                    if (
                        key["cache"] != signature
                        or key["source"] != source
                        or key["backend"] != "cpp"
                        or key["source"]["cpp"] != inputs["library"]
                    ):
                        raise ValueError("paired inputs differ")
                    index[seq, c, m] = r
    if len(index) != 735:
        raise ValueError("incomplete study")
    rows = [flatten(*k, r, cat) for k, r in index.items() for cat in ("Car", "Pedestrian")]
    results = {cat: contrasts(index, cat, blocks, cfg) for cat in ("Car", "Pedestrian")}
    dest.mkdir(parents=True, exist_ok=False)
    with (dest / "tracking.csv").open("x", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    (dest / "summary.json").write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("dest", type=Path)
    summarize(**vars(p.parse_args()))
