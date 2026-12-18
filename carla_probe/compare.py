"""Recompute controller commands and compare two independent Town01 launches."""

import argparse
from pathlib import Path
import json
import numpy as np
from capture import verify, control


def load(folder: Path, impulse: int):
    summary = verify(folder)
    m = json.loads((folder / "meta.json").read_bytes())
    if m["impulse"] != impulse or m["frames"] != 70:
        raise ValueError("wrong protocol")
    rows = [json.loads(line) for line in (folder / "frames.jsonl").read_text().splitlines()]
    for i, r in enumerate(rows):
        points = np.fromfile(folder / f"{i:04}-lidar.bin", dtype="<f4").reshape(-1, 4)
        cmd = control(points, r["speed"])
        act = (0.0, 1.0) if i == impulse else (cmd["throttle"], cmd["brake"])
        if cmd != r["plan"] or act != (r["throttle"], r["brake"]):
            raise ValueError(f"controller mismatch at step {i}")
    return m, rows, summary


def compare(a: Path, b: Path, impulse: int) -> dict:
    meta, x, sa = load(a, -1)
    other, y, sb = load(b, impulse)
    for k in (
        "source",
        "version",
        "town",
        "spawn",
        "ego",
        "lead",
        "mounts",
        "effective",
        "weather",
    ):
        if meta[k] != other[k]:
            raise ValueError("unpaired " + k)
    delta = []
    for i, (r, s) in enumerate(zip(x, y, strict=True)):
        delta.append(
            [
                s["speed"] - r["speed"],
                s["plan"]["range_m"] - r["plan"]["range_m"],
                np.linalg.norm(np.array(s["ego"])[:3, 3] - np.array(r["ego"])[:3, 3]),
            ]
        )
    d = np.array(delta)
    pre = impulse + 1 if impulse >= 0 else len(x)
    return dict(
        reference=sa,
        other=sb,
        spawn=meta["spawn"],
        impulse=impulse,
        columns=["speed_m_s", "range_m", "translation_norm_m"],
        pre_n=pre,
        pre_max_abs=np.abs(d[:pre]).max(axis=0).tolist(),
        identical_lidar_pre=sum(
            r["sensors"]["lidar"]["sha"] == s["sensors"]["lidar"]["sha"]
            for r, s in zip(x[:pre], y[:pre])
        ),
        first_after=d[pre].tolist() if pre < len(d) else None,
        max_abs=np.abs(d).max(axis=0).tolist(),
        last=d[-1].tolist(),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ["reference", "brake", "repeat", "output"]:
        p.add_argument(name, type=Path)
    a = p.parse_args()
    result = dict(
        brake=compare(a.reference, a.brake, 18), repeat=compare(a.reference, a.repeat, -1)
    )
    with a.output.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
    print(result)
