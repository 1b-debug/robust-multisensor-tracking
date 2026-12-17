"""Audit a local study trace against its verified raw cache, without labels."""

import argparse
from collections import Counter
import gzip
import json
from pathlib import Path

from contracts import RiskMonitor, validate_frame
from geometry import Calibration
from observation_cache import read_sequence
from study import receipt, select


def audit(cache: Path, data: Path, run: Path) -> dict:
    meta = json.loads((run / "result.json").read_bytes())
    key = meta["key"]
    recipe = json.loads((cache / "recipe.json").read_bytes())
    if key["cache"] != receipt(cache / "complete.json") or key["sequence"] != recipe["seq"]:
        raise ValueError("wrong detection cache")
    cal = Calibration.read(data / "calib" / (recipe["seq"] + ".txt"))
    if cal.digest != recipe["calibration"]:
        raise ValueError("calibration changed")
    (trace,) = [run / k for k in meta["hashes"] if k.endswith("/tracks.jsonl.gz")]
    if receipt(trace) != meta["hashes"][trace.relative_to(run).as_posix()]:
        raise ValueError("trace changed")
    monitor = RiskMonitor()
    counts = Counter()
    first = None
    with gzip.open(trace, "rt") as stream:
        for row, line in zip(read_sequence(cache), stream, strict=True):
            result = json.loads(line)
            active = any(a <= row["t"] < b for a, b in meta["outages"])
            obs, _, selection = select(row, key["condition"], active, key["method"])
            if selection != result["input"]:
                raise ValueError("selection mismatch")
            validate_frame(row, result, obs, cal)
            ids = {v["id"] for v in result["visible"]}
            visible = [tr for tr in result["tracks"] if tr["id"] in ids]
            risk = monitor.step(result, visible)
            if "risk" in result and result["risk"] != risk:
                raise ValueError("risk mismatch")
            counts[risk["reason"] or "contact"] += 1
            if risk["id"] is not None and first is None:
                first = {"frame": row["frame"], **risk}
    return {"frames": sum(counts.values()), "counts": dict(counts), "first": first}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for arg in ("cache", "data", "run"):
        parser.add_argument(arg, type=Path)
    print(json.dumps(audit(**vars(parser.parse_args())), allow_nan=False))
