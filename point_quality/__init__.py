"""Bounded PointNet-style cluster reliability, with a NumPy-only inference path."""

from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

import numpy as np

POINTS = 64
LAYERS = ((3, 16), (16, 32), (32, 32), (32, 16), (16, 1))


def sample(group: np.ndarray) -> np.ndarray:
    """Canonical ordering before subsampling, centre in metres, keep absolute scale."""
    group = np.asarray(group, dtype=np.float32)
    if group.ndim != 2 or group.shape[1] != 3 or not np.isfinite(group).all():
        raise ValueError("Expected a finite N by 3 point cluster")
    if not len(group):
        return np.zeros((POINTS, 3), dtype=np.float32)
    ordered = group[np.lexsort((group[:, 2], group[:, 1], group[:, 0]))]
    if len(ordered) > POINTS:
        indices = np.linspace(0, len(ordered) - 1, POINTS, dtype=int)
    else:
        indices = np.arange(POINTS) % len(ordered)
    return ((ordered[indices] - ordered.mean(0, dtype=np.float64)) / 4.0).astype(
        np.float32
    )


class PointQuality:
    """Independent per-cluster probabilities from local coordinates only."""

    def __init__(self, path: str | Path):
        self.layers = []
        with np.load(path, allow_pickle=False) as model:
            if model["version"].item() != 1:
                raise ValueError("Unsupported point quality schema")
            for k, (nin, nout) in enumerate(LAYERS):
                w, b = model[f"w{k}"], model[f"b{k}"]
                if (
                    w.shape != (nin, nout)
                    or b.shape != (nout,)
                    or not np.isfinite(w).all()
                    or not np.isfinite(b).all()
                ):
                    raise ValueError(f"Invalid point quality layer {k}")
                self.layers.append((w, b))

    def __call__(self, groups: Sequence[np.ndarray]) -> np.ndarray:
        if not len(groups):
            return np.empty(0, dtype=np.float32)
        x = np.stack([sample(g) for g in groups])
        for index, (weight, bias) in enumerate(self.layers):
            if index == 3:
                x = x.max(axis=1)
            x = x @ weight + bias
            if index < len(self.layers) - 1:
                np.maximum(x, 0, out=x)
        score = 1 / (1 + np.exp(-np.clip(x[:, 0], -40, 40)))
        score[[len(g) == 0 for g in groups]] = 0
        return score

    def apply(self, candidates: list[tuple]) -> list:
        scores = self([g for _, g in candidates])
        return [
            replace(observation, quality=float(q))
            for (observation, _), q in zip(candidates, scores, strict=True)
        ]
