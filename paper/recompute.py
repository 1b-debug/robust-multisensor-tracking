"""Reconstruct the paper's denominators and diagnostic contrasts from public tables."""

from pathlib import Path
import json
import csv
import statistics

root = Path(__file__).resolve().parents[1] / "results"
d = root / "tracking-v1"
rows = list(csv.DictReader((d / "tracking.csv").open()))
assert len(rows) == 1470
scores = json.loads((d / "summary.json").read_bytes())
diag = json.loads((d / "strata.json").read_bytes())
for group in ["clean", "joint"]:
    for m in ["V", "L", "F", "Q", "I", "QI"]:
        sub = [
            r
            for r in rows
            if r["method"] == m and r["condition"] == group and r["category"] == "Car"
        ]
        assert len(sub) == 7
        print(
            group,
            m,
            *[
                round(statistics.mean(float(r[k]) for r in sub), 3)
                for k in ["2d_HOTA", "3d_HOTA", "3d_DetA", "3d_AssA", "3d_IDF1"]
            ],
        )
        if m not in ["F", "QI"]:
            continue
        data = [s[group + "-" + m] for s in diag.values()]
        for key in "012":
            print(key, *[sum(s["Car"][key][v] for s in data) for v in ["matched", "n"]])
        for h in ("1.0s", "2.0s"):
            print(h, sum(int(r[h + "_eligible"]) for r in sub))
            for t in ["ade", "fde"]:
                n = sum(int(r[h + "_" + t + "_n"]) for r in sub)
                print(
                    t,
                    n,
                    *[
                        round(
                            sum(
                                int(r[h + "_" + t + "_n"])
                                * float(r[h + "_" + kind + t + "_m"] or 0)
                                for r in sub
                            )
                            / n,
                            3,
                        )
                        for kind in ["", "hold_"]
                    ],
                )
for name, v in scores["Car"]["primary"].items():
    print(name, v["mean"], v["ci95"])
for c in ["normal", "outage", "joint", "occlusion"]:
    a = list(csv.DictReader((root / "h4-v1/runs.csv").open()))
    print(
        c,
        *[
            round(
                statistics.mean(float(r[k]) for r in a if r["condition"] == c and r["method"] == m),
                4,
            )
            for m in ("F", "QI")
            for k in ("min_separation", "rms_jerk")
        ],
    )
