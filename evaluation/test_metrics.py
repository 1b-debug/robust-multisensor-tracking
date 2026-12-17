"""Known-answer tests. All geometry in metres, values in float64."""

import numpy as np
import pytest
from shapely.geometry import Polygon

from .baseline import run
from .metrics import evaluate
from .overlap import footprint, iou3d, overlaps


def box(identity=1, x=0.0):
    return {
        "id": identity,
        "category": "Car",
        "center": [x, 0.0, 20.0],
        "dimensions": [4.0, 2.0, 2.0],
        "bbox": [100.0 + x * 10, 60.0, 200.0 + x * 10, 130.0],
        "yaw": 0.0,
    }


def scene(tmp_path, n=2):
    labels = tmp_path / "gt.txt"
    labels.write_text(
        "".join(f"{i} 5 Car 0 0 0 100 60 200 130 2 2 4 0 1 20 0\n" for i in range(n))
    )
    frames = [
        {"frame": i, "t": i / 10, "pose": np.eye(4).tolist(), "tracks": [box()]}
        for i in range(n)
    ]
    return frames, labels


def test_geometry():
    assert iou3d(box(), box(x=2)) == pytest.approx(1 / 3)
    assert iou3d(box(), dict(box(), yaw=np.pi / 2)) == pytest.approx(1 / 3)
    assert iou3d(box(), box(x=4)) == 0
    assert overlaps([], [box()]).shape == (0, 1)
    with pytest.raises(ValueError):
        iou3d(box(), dict(box(), dimensions=[1, 0, 1]))
    rng = np.random.default_rng(21)
    for _ in range(200):
        a, b = [
            dict(
                box(),
                center=rng.normal(size=3).tolist(),
                yaw=rng.uniform(-np.pi, np.pi),
            )
            for _ in range(2)
        ]
        height = max(0.0, 2.0 - abs(a["center"][1] - b["center"][1]))
        common = Polygon(footprint(a)).intersection(Polygon(footprint(b))).area * height
        assert iou3d(a, b) == pytest.approx(
            common / (32 - common), abs=1e-11, rel=1e-11
        )


def test_perfect_switch_and_miss(tmp_path):
    frames, labels = scene(tmp_path)
    result = evaluate(frames, labels)
    for key in ("2d", "3d"):
        assert result[key]["HOTA"] == pytest.approx(100)
        assert result[key]["IDF1"] == pytest.approx(100)
    frames[1]["tracks"] = [box(2)]
    switch = evaluate(frames, labels)
    assert switch["3d"]["IDSW"] == 1
    assert switch["3d"]["HOTA"] == pytest.approx(100 / np.sqrt(2))
    frames[1]["tracks"] = []
    miss = evaluate(frames, labels)
    assert miss["3d"]["CLR_FN"] == 1
    assert miss["3d"]["HOTA"] == pytest.approx(50)
    frames[0]["tracks"] = []
    assert evaluate(frames, labels)["3d"]["HOTA"] == 0


def test_independent_geometry_and_ignores(tmp_path):
    frames, labels = scene(tmp_path, 1)
    with labels.open("a") as f:
        f.write("0 10 Van 0 0 0 300 60 400 130 2 2 4 20 1 20 0\n")
        f.write("0 -1 DontCare -1 -1 -10 500 60 600 130 -1 -1 -1 -1 -1 -1 -10\n")
        f.write("0 12 Pedestrian 0 0 0 400 60 500 130 2 2 4 30 1 20 0\n")
    frames[0]["tracks"] = [
        dict(box(), center=[0, 0, 40]),
        box(2, 20),
        box(3, 40),
        box(4, 60),
        dict(box(5, 30), category="Pedestrian"),
    ]
    result = evaluate(frames, labels)
    assert result["2d"]["CLR_TP"] == 1 and result["2d"]["CLR_FP"] == 1
    assert result["3d"]["CLR_TP"] == 0 and result["3d"]["CLR_FP"] == 2
    assert result["ignored_prediction_ids"] == [[0, 2], [0, 3]]
    assert evaluate(frames, labels, "Pedestrian")["3d"]["HOTA"] == pytest.approx(100)
    frames[0]["tracks"].append(box())
    with pytest.raises(ValueError):
        evaluate(frames, labels)


def test_recovery_and_prediction(tmp_path):
    frames, labels = scene(tmp_path, 15)
    for f in frames:
        f["tracks"][0]["forecast"] = {
            str(k / 10): [0.0, 0.0, 20.0] for k in range(1, 11)
        }
    frames[3]["tracks"] = []
    frames[4]["tracks"] = [box(2)]
    report = evaluate(frames, labels, outages=[(0.3, 0.4)])["diagnostics"]
    assert report["wrong_first"] == 1
    assert report["mean_delay_s"] == pytest.approx(0.1)
    assert report["forecast"]["1.0"]["ade_m"] == 0
    assert report["forecast"]["1.0"]["hold_ade_m"] == 0
    assert report["forecast"]["1.0"]["hold_fde_m"] == 0
    assert report["forecast"]["1.0"]["ade_n"] == 3
    assert report["forecast"]["2.0"]["ade_m"] is None


def test_lidar_baseline(tmp_path):
    frames, _ = scene(tmp_path, 5)
    for f in frames:
        f.pop("tracks")
        f.update(
            shape=[400, 1200, 3],
            observations=[
                dict(box(), sensor="lidar"),
                dict(box(2, 3), sensor="camera"),
            ],
        )
    result = run(frames, np.array([[700, 0, 600, 0], [0, 700, 200, 0], [0, 0, 1, 0]]))
    assert [len(f["tracks"]) for f in result] == [0, 0, 1, 1, 1]
    assert result[-1]["tracks"][0]["id"] == 1
    assert np.linalg.eigvalsh(result[-1]["tracks"][0]["covariance"]).min() > 0
