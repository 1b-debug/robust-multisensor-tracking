"""Two single-axis comparisons from the released tracking and feedback results."""

import csv
import json
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "results"
INK = "#22374C"
TEAL = "#00756F"
RUST = "#AE4C26"
mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 8,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "svg.hashsalt": "paired-v1",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.linewidth": 0.6,
        "axes.edgecolor": INK,
        "text.color": INK,
        "xtick.color": INK,
        "ytick.color": INK,
    }
)


def start(height: float):
    fig, ax = plt.subplots(figsize=(156 / 25.4, height / 25.4))
    fig.subplots_adjust(left=0.255, right=0.975, top=0.96, bottom=16 / height)
    ax.tick_params(axis="y", length=0, pad=7)
    ax.tick_params(axis="x", width=0.6, length=3)
    ax.axvline(0, color=INK, lw=0.8)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#DAE1E6", lw=0.5)
    return fig, ax


def save(fig, name: str):
    fig.savefig(HERE / f"{name}.pdf", metadata={"CreationDate": None})
    fig.savefig(HERE / f"{name}.svg", metadata={"Date": None})
    path = HERE / f"{name}.svg"
    lines = path.read_text(encoding="utf8").splitlines()
    path.write_text("\n".join(s.rstrip() for s in lines) + "\n", encoding="utf8", newline="\n")
    fig.savefig(HERE / f"{name}.png", dpi=600)
    plt.close(fig)


def tracking():
    cfg = json.loads((HERE.parent / "configs/tracking-v1.json").read_bytes())
    data = json.loads((RESULTS / "tracking-v1/summary.json").read_bytes())["Car"]
    keys = ["clean", *cfg["primary"]]
    names = [
        "Primary mean",
        "Clean",
        "Low light",
        "50% points",
        "25% points",
        "Joint",
        "Occlusion",
        "Camera off 0.5 s",
        "Camera off 1 s",
        "Camera off 2 s",
        "LiDAR off 0.5 s",
        "LiDAR off 1 s",
        "LiDAR off 2 s",
    ]
    rows = [data["primary"]["QI-F"], *[data["condition"][k] for k in keys]]
    assert round(rows[0]["mean"], 3) == 0.157 and len(names) == len(rows)
    fig, ax = start(99)
    for j, r in enumerate(rows):
        assert len(r["sequences"]) == 7
        lo, hi = r["ci95"]
        x = r["mean"]
        ax.errorbar(
            x,
            -j,
            xerr=[[x - lo], [hi - x]],
            fmt="D" if not j else "o",
            color=TEAL if not j else INK,
            capsize=2,
            ms=5 if not j else 3,
            lw=1.4 if not j else 0.8,
        )
    ax.axhline(-0.5, color="#A2B2BA", lw=0.6)
    ax.set_yticks(-np.arange(len(names)), names)
    ax.get_yticklabels()[0].set_weight("bold")
    ax.set_xlabel("Car 3D HOTA difference (QI − F, points)", labelpad=6)
    save(fig, "tracking")


def clearance():
    with (RESULTS / "h4-v1/paired.csv").open() as f:
        rows = list(csv.DictReader(f))
    lookup = {(r["scene"], int(r["seed"]), r["condition"]): float(r["separation_m"]) for r in rows}
    assert len(lookup) == len(rows) == 24
    assert round(np.mean([v for k, v in lookup.items() if k[-1] != "normal"]), 5) == 0.00329
    fig, ax = start(75)
    for j, c in enumerate(["normal", "outage", "occlusion", "joint"]):
        for k, (scene, marker, color) in enumerate([("brake", "o", TEAL), ("merge", "s", RUST)]):
            x = [lookup[scene, seed, c] for seed in [101, 202, 303]]
            ax.scatter(
                x,
                -j + 0.10 - k * 0.20 + np.array([0.06, 0, -0.06]),
                s=14,
                marker=marker,
                color=color,
                label=scene.capitalize() if j == 0 else None,
            )
    ax.set_yticks([0, -1, -2, -3], ["Normal", "LiDAR outage", "Occlusion", "Joint"])
    ax.set_ylim(-3.42, 0.87)
    ax.grid(False)
    ax.legend(frameon=False, ncol=2, loc="upper left", handletextpad=0.25, columnspacing=1.2)
    ax.set_xlabel("Minimum separation difference (QI − F, m)", labelpad=6)
    save(fig, "clearance")


if __name__ == "__main__":
    tracking()
    clearance()
