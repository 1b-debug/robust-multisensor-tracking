"""Oriented KITTI box overlap via half-plane clipping in the x,z plane."""

from collections.abc import Sequence
from math import cos, hypot, sin

import numpy as np


def validate(box: dict) -> None:
    x, y, z = box["center"]
    length, width, height = box["dimensions"]
    if (
        min(length, width, height) <= 0
        or not np.isfinite([x, y, z, length, width, height, box["yaw"]]).all()
    ):
        raise ValueError("invalid oriented box")


def footprint(box: dict) -> list[tuple[float, float]]:
    x, _, z = box["center"]
    length, width, _ = box["dimensions"]
    c, s = cos(box["yaw"]), sin(box["yaw"])
    return [
        (x + c * u + s * v, z - s * u + c * v)
        for u, v in (
            (-length / 2, -width / 2),
            (length / 2, -width / 2),
            (length / 2, width / 2),
            (-length / 2, width / 2),
        )
    ]


def _clip(points: list, a: tuple, b: tuple) -> list:
    def side(p: tuple) -> float:
        return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])

    out = []
    prev = points[-1]
    d = side(prev)
    for point in points:
        e = side(point)
        if (d >= 0) != (e >= 0):
            t = d / (d - e)
            out.append(
                (prev[0] + t * (point[0] - prev[0]), prev[1] + t * (point[1] - prev[1]))
            )
        if e >= 0:
            out.append(point)
        prev, d = point, e
    return out


def _prepare(box: dict) -> tuple:
    validate(box)
    x, y, z = box["center"]
    length, width, h = box["dimensions"]
    return (
        x,
        z,
        y - h / 2,
        y + h / 2,
        hypot(length, width) / 2,
        length * width * h,
        footprint(box),
    )


def _iou(a: tuple, b: tuple) -> float:
    height = min(a[3], b[3]) - max(a[2], b[2])
    if height <= 0 or hypot(a[0] - b[0], a[1] - b[1]) >= a[4] + b[4]:
        return 0.0
    polygon = a[-1]
    for i, point in enumerate(b[-1]):
        polygon = _clip(polygon, b[-1][i - 1], point)
        if len(polygon) < 3:
            return 0.0
    area = (
        abs(
            sum(
                polygon[i - 1][0] * p[1] - polygon[i - 1][1] * p[0]
                for i, p in enumerate(polygon)
            )
        )
        / 2
    )
    inter = min(area * height, a[5], b[5])
    return inter / (a[5] + b[5] - inter)


def iou3d(a: dict, b: dict) -> float:
    return _iou(_prepare(a), _prepare(b))


def overlaps(left: Sequence[dict], right: Sequence[dict]) -> np.ndarray:
    a, b = list(map(_prepare, left)), list(map(_prepare, right))
    return np.array([[_iou(x, y) for y in b] for x in a], dtype=float).reshape(
        len(a), len(b)
    )
