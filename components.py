"""Fetch missing public siblings at registered commits. Never change an existing checkout."""

import argparse
from pathlib import Path
import subprocess
import os

PINS = {
    "robotics-state-estimation": (
        "2d16cc962db8e5610643745bef3c0cc247191231",
        ["robotics_estimation/__init__.py", "robotics_estimation/native.py"],
    ),
    "mot17-kalman-tracker": ("472937f0d7410775da83147040ee5dad52d7ebb7", ["lifecycle.py"]),
    "vehicle-path-tracking": ("1c986a7f7d2ac22e0c2e8d09644a6600de03b5d1", ["control.py"]),
    "coco2017-scratch-detector": ("621fffb5d5f34e04c6dba9d9e68b14617ede9c40", ["detector.py"]),
}


def ensure(parent: Path, fetch: bool = False, mirror: Path | None = None) -> None:
    for name, (commit, paths) in PINS.items():
        folder = parent / name
        if not folder.exists():
            if not fetch:
                raise FileNotFoundError(
                    f"Missing {name}. Run python components.py --fetch in a fresh workspace."
                )
            url = str(mirror / name) if mirror else f"https://github.com/1b-debug/{name}.git"
            env = dict(os.environ, GIT_TERMINAL_PROMPT="0", GCM_INTERACTIVE="never")
            subprocess.run(
                ["git", "clone", "--no-checkout", "--no-local", url, str(folder)],
                check=True,
                env=env,
            )
            subprocess.run(["git", "-C", folder, "checkout", "--detach", commit], check=True)
        if not (folder / ".git").exists():
            raise ValueError(f"{name} is not an independent Git checkout")
        for relative in paths:
            expected = subprocess.check_output(
                ["git", "-C", folder, "show", f"{commit}:{relative}"]
            )
            if (folder / relative).read_bytes().replace(b"\r\n", b"\n") != expected.replace(
                b"\r\n", b"\n"
            ):
                raise ValueError(
                    f"Different source in {name}/{relative}. Use a separate workspace."
                )
        print(name, commit, "runtime source verified")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument("--mirror", type=Path, help="offline directory of sibling Git repositories")
    options = parser.parse_args()
    ensure(Path(__file__).resolve().parents[1], options.fetch, options.mirror)
