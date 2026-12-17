"""Exploratory development perturbations on cached points. No detector or tracker run."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .prepare import DEV, TRAIN, verified
from .study import audit
from .train import BATCH, Reliability, atomic, report


def perturb(points: np.ndarray) -> dict[str, np.ndarray]:
    """Keep centres, proposal identities and labels fixed. Simulate missing input rows."""
    if points.ndim != 3 or points.shape[1:] != (64, 3):
        raise ValueError("Expected preprocessed 64 × 3 points")
    rng = np.random.default_rng(1701)
    indices = rng.random(points.shape[:2]).argsort(axis=1)[:, :16]
    sparse = np.take_along_axis(points, indices[..., None], axis=1)
    rotated = points.copy()
    rotated[..., 0] = -points[..., 1]
    rotated[..., 1] = points[..., 0]
    return {
        "original": points,
        "retain_16_rows": np.tile(sparse, (1, 4, 1)),
        "yaw_plus_90": rotated,
    }


@torch.no_grad()
def evaluate(root: Path) -> dict:
    torch.set_num_threads(3)
    results = audit(root)
    with np.load(verified(root / "cache", DEV)) as dev:
        rows = dev["rows"]
        inputs = perturb(dev["points"])
    positives = total = 0
    for seq in TRAIN:
        with np.load(verified(root / "cache", seq)) as data:
            labels = data["rows"][:, -1]
            positives += int(labels.sum())
            total += len(labels)
    prior = positives / total
    diagnosis = {
        "sequence": DEV,
        "training": {"positive": positives, "n": total, "prevalence": prior},
        "constant": report(rows, np.full(len(rows), prior)),
        "seeds": {},
    }
    for seed, record in results.items():
        out = root / f"pointnet-v1-s{seed}"
        latest = json.loads((out / "latest.json").read_bytes())
        state = torch.load(out / latest["name"], map_location="cpu", weights_only=True)
        if state["step"] != record["steps"] or state["epoch"] != 12:
            raise ValueError("Expected terminal checkpoint")
        net = Reliability()
        net.load_state_dict(state["model"])
        net.eval()
        p = np.load(out / "dev.npy")
        metrics = {}
        for condition, x in inputs.items():
            probs = torch.cat([net(a).sigmoid() for a in torch.from_numpy(x).split(BATCH)]).numpy()
            if condition == "original":
                np.testing.assert_allclose(probs, p, rtol=2e-6, atol=2e-6)
                baseline = probs
            metrics[condition] = {
                "scores": report(rows, probs),
                "mean_absolute_change": float(np.abs(probs - baseline).mean()),
                "threshold_flips": int(np.count_nonzero((probs >= 0.5) != (baseline >= 0.5))),
            }
        diagnosis["seeds"][seed] = metrics
    return diagnosis


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    root = parser.parse_args().root
    evidence = evaluate(root)
    output = root / "sensitivity.json"
    if not output.exists():
        atomic(output, evidence)
    elif json.loads(output.read_bytes()) != evidence:
        raise ValueError("Sensitivity differs")
    print("Verified", list(evidence["seeds"]))
