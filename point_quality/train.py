"""Learn local support of geometry-only LiDAR proposals on the frozen split."""

import argparse
import hashlib
import json
import os
import platform
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import torch
from torch import nn

from . import LAYERS, POINTS, PointQuality
from .prepare import DEV, TRAIN, digest, verified

HERE = Path(__file__).resolve().parent
LR = 0.002
BATCH = 256


class Reliability(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.layers = nn.ModuleList(nn.Linear(i, o) for i, o in LAYERS)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for k, layer in enumerate(self.layers):
            if k == 3:
                x = x.amax(dim=1)
            x = layer(x)
            if k + 1 < len(self.layers):
                x = x.relu()
        return x[:, 0]

    def export(self, path: Path) -> None:
        values = {"version": np.array(1)}
        for i, layer in enumerate(self.layers):
            values[f"w{i}"] = layer.weight.detach().numpy().T.copy()
            values[f"b{i}"] = layer.bias.detach().numpy().copy()
        with path.with_suffix(".tmp").open("wb") as f:
            np.savez(f, **values)
        PointQuality(path.with_suffix(".tmp"))
        path.with_suffix(".tmp").replace(path)


def metrics(labels: np.ndarray, scores: np.ndarray) -> dict:
    y = np.asarray(labels, dtype=float)
    p = np.asarray(scores, dtype=float)
    if (
        y.shape != p.shape
        or y.ndim != 1
        or not np.isin(y, [0, 1]).all()
        or not ((p >= 0) & (p <= 1)).all()
    ):
        raise ValueError("Expected binary labels and finite probabilities")
    chosen = p >= 0.5
    positive = y == 1
    result = {
        "n": len(y),
        "positive": int(positive.sum()),
        "tp": int((positive & chosen).sum()),
        "fp": int((~positive & chosen).sum()),
        "fn": int((positive & ~chosen).sum()),
        "brier": float(np.mean((p - y) ** 2)) if len(y) else None,
        "ap": None,
    }
    if positive.any():
        order = np.argsort(-p, kind="stable")
        end = np.r_[np.flatnonzero(np.diff(p[order])), len(p) - 1]
        hits = np.cumsum(y[order])[end]
        result["ap"] = float(
            np.dot(np.diff(np.r_[0, hits]), hits / (1 + end)) / hits[-1]
        )
    return result


def report(rows: np.ndarray, p: np.ndarray) -> dict:
    groups = {
        "all": np.ones(len(rows), bool),
        "Car": rows[:, 2] == 1,
        "Pedestrian": rows[:, 2] == 0,
    }
    return {name: metrics(rows[mask, -1], p[mask]) for name, mask in groups.items()}


def atomic(path: Path, data: dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf8")
    tmp.replace(path)


def now() -> str:
    return datetime.now(UTC).isoformat()


def augment(x: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    n = len(x)
    angle = (torch.rand(n, 1, generator=gen) - 0.5) * np.pi / 6
    a, b, z = x.unbind(-1)
    c, s = angle.cos(), angle.sin()
    xyz = torch.stack((a * c - b * s, a * s + b * c, z), dim=-1)
    order = torch.rand(n, POINTS, generator=gen).argsort(1)
    return xyz.gather(1, order[:, :, None].expand(-1, -1, 3))


def checksum(tensor: torch.Tensor) -> str:
    return hashlib.sha256(tensor.detach().numpy().tobytes()).hexdigest()


def save_epoch(out: Path, state: dict) -> None:
    name = f"epoch-{state['epoch']:02}.pt"
    tmp = out / (name + ".tmp")
    torch.save(state, tmp)
    check = torch.load(tmp, weights_only=True, map_location="cpu")
    if check["epoch"] != state["epoch"] or check["key"] != state["key"]:
        raise RuntimeError("Checkpoint integrity failed")
    for key, value in state["model"].items():
        torch.testing.assert_close(check["model"][key], value, rtol=0, atol=0)
    tmp.replace(out / name)
    pointer = out / "latest.json"
    if pointer.exists():
        atomic(out / "previous.json", json.loads(pointer.read_bytes()))
    atomic(
        pointer, {"name": name, "sha256": digest(out / name), "epoch": state["epoch"]}
    )


def train(
    cache: Path, out: Path, seed: int, pilot: bool, resume: bool, interrupt: int | None
) -> None:
    started = time.perf_counter()
    if (out / "results.json").exists():
        raise FileExistsError("Already complete")
    torch.set_num_threads(3)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(seed)
    epochs = 2 if pilot else 12
    sequences = TRAIN[:4] if pilot else TRAIN
    paths = {seq: verified(cache, seq) for seq in (*sequences, DEV)}
    net = Reliability()
    optimizer = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=0.0001)
    config = {
        "seed": seed,
        "epochs": epochs,
        "train": sequences,
        "dev": DEV,
        "batch": BATCH,
        "lr": LR,
        "weight_decay": 0.0001,
        "device": "cpu",
        "threads": 3,
        "optimizer": "AdamW",
        "amp": False,
        "schedule": "constant",
        "accumulation": 1,
        "dtype": "fp32",
        "torch": str(torch.__version__),
        "numpy": np.__version__,
        "python": platform.python_version(),
        "source": {
            p.name: digest(p)
            for p in [
                Path(__file__),
                HERE / "__init__.py",
                HERE / "prepare.py",
                HERE / "protocol.md",
            ]
        },
        "cache": {seq: digest(p) for seq, p in paths.items()},
        "receipts": {seq: digest(cache / (seq + ".json")) for seq in paths},
        "initial": checksum(torch.cat([v.flatten() for v in net.parameters()])),
    }
    key = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    manifest = out / "manifest.json"
    start = 0
    parent = None
    if resume:
        parent = json.loads((out / "latest.json").read_bytes())
        path = out / parent["name"]
        if (
            digest(path) != parent["sha256"]
            or json.loads(manifest.read_bytes())["key"] != key
        ):
            raise ValueError("Invalid parent or inputs")
        state = torch.load(path, map_location="cpu", weights_only=True)
        if state["key"] != key or state["epoch"] != parent["epoch"]:
            raise ValueError("Incompatible training state")
        net.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        start = state["epoch"]
        torch.set_rng_state(state["torch_rng"])
    else:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=HERE, text=True
        ).strip()
        dirty = subprocess.check_output(
            ["git", "status", "--short", "."], cwd=HERE, text=True
        ).splitlines()
        atomic(
            manifest,
            dict(
                config,
                key=key,
                run_id=out.name,
                started=now(),
                commit=commit,
                dirty=dirty,
                processor=platform.processor(),
            ),
        )
    data = []
    labels = []
    for seq in sequences:
        with np.load(paths[seq]) as arr:
            data.append(arr["points"])
            labels.append(arr["rows"][:, -1])
    x = torch.from_numpy(np.concatenate(data))
    y = torch.from_numpy(np.concatenate(labels))
    del data, labels
    with np.load(paths[DEV]) as dev:
        dx = torch.from_numpy(dev["points"])
        rows = dev["rows"]
    batches = (len(x) + BATCH - 1) // BATCH
    attempt = out / f"attempt-{time.time_ns()}.jsonl"
    with attempt.open("x") as f:
        print(
            json.dumps({"time": now(), "parent": parent, "start": start}),
            file=f,
            flush=True,
        )
        for epoch in range(start + 1, epochs + 1):
            tic = time.perf_counter()
            gen = torch.Generator().manual_seed(epoch + seed * 1009)
            order = torch.randperm(len(x), generator=gen)
            losses = []
            for batch, idx in enumerate(order.split(BATCH)):
                points = augment(x[idx], gen)
                optimizer.zero_grad(set_to_none=True)
                loss = nn.functional.binary_cross_entropy_with_logits(
                    net(points), y[idx]
                )
                if not torch.isfinite(loss):
                    raise RuntimeError("Nonfinite loss")
                loss.backward()
                if not all(torch.isfinite(p.grad).all() for p in net.parameters()):
                    raise RuntimeError("Nonfinite gradients")
                optimizer.step()
                losses.append(float(loss.detach()) * len(idx))
                step = (epoch - 1) * batches + batch + 1
                entry = {
                    "epoch": epoch,
                    "step": step,
                    "loss": loss.item(),
                    "lr": optimizer.param_groups[0]["lr"],
                    "index": checksum(idx),
                    "aug": checksum(points),
                }
                print(json.dumps(entry), file=f, flush=True)
                if step == interrupt:
                    print("Planned stop within epoch", epoch, step, flush=True)
                    return
            with torch.no_grad():
                prob = torch.cat([net(v).sigmoid() for v in dx.split(BATCH)]).numpy()
            summary = {
                "epoch": epoch,
                "step": step,
                "loss": sum(losses) / len(y),
                "dev": metrics(rows[:, -1], prob),
                "seconds": time.perf_counter() - tic,
                "order": checksum(order),
            }
            print(json.dumps(summary), flush=True)
            atomic(out / f"epoch-{epoch:02}.json", summary)
            save_epoch(
                out,
                {
                    "key": key,
                    "model": net.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "epoch": epoch,
                    "step": step,
                    "torch_rng": torch.get_rng_state(),
                    "scheduler": "constant",
                    "scaler": None,
                    "position": epoch * len(x),
                },
            )

    model = out / "quality.npz"
    net.export(model)
    # Compare both implementations on centered, already sampled cache entries.
    numpy_net = PointQuality(model)
    activations = dx.numpy()
    for i, (w, b) in enumerate(numpy_net.layers):
        if i == 3:
            activations = activations.max(axis=1)
        activations = activations @ w + b
        if i < 4:
            activations = np.maximum(activations, 0)
    pred = 1 / (1 + np.exp(-np.clip(activations[:, 0], -40, 40)))
    with torch.no_grad():
        ref = torch.cat([net(v).sigmoid() for v in dx.split(BATCH)]).numpy()
    np.testing.assert_allclose(pred, ref, atol=2e-6, rtol=2e-6)
    np.save(out / "dev.npy", pred)
    atomic(
        out / "results.json",
        {
            "seed": seed,
            "end": now(),
            "steps": batches * epochs,
            "n": len(y),
            "train_positives": int(y.sum()),
            "geometry": report(rows, rows[:, 3]),
            "learned": report(rows, pred),
            "seconds_this_attempt": time.perf_counter() - started,
            "model_sha256": digest(model),
            "bytes": model.stat().st_size,
            "predictions_sha256": digest(out / "dev.npy"),
            "max_abs": float(np.max(np.abs(pred - ref))),
            "exit_code": 0,
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("cache", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--seed", type=int, required=True, choices=[17, 29, 43])
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--interrupt", type=int)
    args = parser.parse_args()
    if args.interrupt and not args.pilot:
        parser.error("Interruption test is pilot-only")
    if not args.resume:
        args.out.mkdir(parents=True, exist_ok=False)
    with (args.out / "lock").open("a+b") as stream:
        stream.seek(0)
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        train(args.cache, args.out, args.seed, args.pilot, args.resume, args.interrupt)


if __name__ == "__main__":
    main()
