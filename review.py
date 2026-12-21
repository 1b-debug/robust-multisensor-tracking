"""不依赖模型或外部数据，重算公开配对表并核对逐帧回放。"""

import argparse
import csv
import json
import sys
from math import isclose
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent


def table(path):
    with (ROOT / "results" / path).open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--interval", action="store_true", help="用 NumPy 重算分块区间")
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("请关闭优化模式以启用校验")
    tracking = table("tracking-v1/tracking.csv")
    index = {(r["sequence"], r["condition"], r["method"], r["category"]): r for r in tracking}
    assert len(index) == len(tracking) == 1470
    cfg = json.loads((ROOT / "configs/tracking-v1.json").read_bytes())
    summary = json.loads((ROOT / "results/tracking-v1/summary.json").read_bytes())["Car"]
    ref = summary["primary"]["QI-F"]
    assert len(ref["sequences"]) == 7 and len(set(cfg["primary"])) == 11
    diffs = {}
    for seq, expected in ref["sequences"].items():
        for condition in cfg["primary"]:
            f, qi = (index[seq, condition, method, "Car"] for method in ("F", "QI"))
            assert f["cache"] == qi["cache"]
            diffs[seq, condition] = float(qi["3d_HOTA"]) - float(f["3d_HOTA"])
        delta = mean(diffs[seq, c] for c in cfg["primary"])
        assert isclose(delta, expected, abs_tol=1e-10)
        print(f"{seq}  {delta:+.3f}")
    for condition in cfg["primary"]:
        observed = mean(diffs[s, condition] for s in ref["sequences"])
        assert isclose(observed, summary["condition"][condition]["mean"], abs_tol=1e-10)
    assert isclose(mean(diffs.values()), ref["mean"], abs_tol=1e-10)
    print(f"77 对车辆跟踪差值均值 {mean(diffs.values()):+.3f} 点")
    if args.interval:
        from summarize import resample

        split = json.loads((ROOT / "configs/split.json").read_bytes())
        groups = {r["sequence"]: r["group"] for r in split if r["split"] == "evaluation"}
        effects = {s: mean(diffs[s, c] for c in cfg["primary"]) for s in groups}
        interval = resample(effects, groups, **cfg["bootstrap"])["ci95"]
        for a, b in zip(interval, ref["ci95"], strict=True):
            assert isclose(a, b, abs_tol=1e-10)
        print(f"95% 分块区间 [{interval[0]:+.3f}, {interval[1]:+.3f}]")

    def key(r):
        return r["scene"], r["seed"], r["condition"]

    runs = table("h4-v1/runs.csv")
    values = {(key(r), r["method"]): float(r["min_separation"]) for r in runs}
    pairs = table("h4-v1/paired.csv")
    assert len(values) == len(runs) == 78 and len({key(r) for r in pairs}) == len(pairs) == 24
    degraded = []
    for r in pairs:
        change = values[key(r), "QI"] - values[key(r), "F"]
        assert isclose(change, float(r["separation_m"]), abs_tol=1e-10)
        if r["condition"] != "normal":
            degraded.append(change)
    assert len(degraded) == 18 and round(mean(degraded), 5) == 0.00329
    html = (ROOT / "talk/replay.html").read_text(encoding="utf8")
    rows, _ = json.JSONDecoder().raw_decode(html.split("const rows=", 1)[1])
    assert rows == [list(r.values()) for r in table("h4-v1/case.csv")]
    assert len(rows) == 32 and rows[30][8] == "2.5" and float(rows[31][-1]) < 0
    print(f"18 对退化最小间距差均值 {mean(degraded):+.5f} m，32 帧回放一致")


if __name__ == "__main__":
    main()
