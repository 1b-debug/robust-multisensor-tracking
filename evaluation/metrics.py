"""Local KITTI 2D and projection-filtered 3D evaluation. No test server access."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.optimize import linear_sum_assignment
from trackeval.datasets.kitti_2d_box import Kitti2DBox
from trackeval.metrics import CLEAR, HOTA, Identity

from .overlap import overlaps, validate


def prepare(frames: list[dict], labels: Path, category: str) -> tuple:
    """Run the actual KITTI reader and preprocessor. Confidence stores source row index."""
    if category not in ("Car", "Pedestrian") or not frames:
        raise ValueError("require a non-empty sequence and a supported class")
    gt = [[] for _ in frames]
    labels = Path(labels)
    lines = labels.read_text().splitlines()
    for line in lines:
        row = line.split()
        i = int(row[0])
        if not 0 <= i < len(gt):
            raise ValueError("label outside sequence")
        if row[2] != category or int(row[3]) > 0 or int(row[4]) > 2:
            continue
        h, w, length, x, y, z, yaw = map(float, row[10:17])
        if z <= 0 or int(row[1]) < 0:
            raise ValueError("invalid ground truth")
        gt[i].append(
            {
                "id": int(row[1]),
                "center": [x, y - h / 2, z],
                "dimensions": [length, w, h],
                "yaw": yaw,
                "bbox": list(map(float, row[6:10])),
            }
        )
    predictions = []
    for i, frame in enumerate(frames):
        if (
            frame["frame"] != i
            or not np.isfinite(frame["t"])
            or (i and frame["t"] <= frames[i - 1]["t"])
        ):
            raise ValueError("invalid frame index or timestamp")
        ids = set()
        for ix, tr in enumerate(frame["tracks"]):
            if tr["category"] != category:
                continue
            validate(tr)
            x, y, r, b = tr["bbox"]
            if x >= r or y >= b or not np.isfinite(tr["bbox"]).all():
                raise ValueError("invalid pixel box")
            if (
                tr["id"] in ids
                or not isinstance(tr["id"], int)
                or not 0 <= tr["id"] <= 1000000
            ):
                raise ValueError("duplicate or invalid track ID")
            ids.add(tr["id"])
            fields = [
                i,
                tr["id"],
                category,
                0,
                0,
                0,
                x,
                y,
                r,
                b,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                ix,
            ]
            predictions.append(" ".join(map(str, fields)))
    with TemporaryDirectory() as directory:
        root = Path(directory)
        (root / "label_02").mkdir()
        (root / "model/data").mkdir(parents=True)
        (root / "evaluate_tracking.seqmap.training").write_text(
            f"0000 empty 000000 {len(frames):06d}\n"
        )
        (root / "label_02/0000.txt").write_text("\n".join(lines))
        (root / "model/data/0000.txt").write_text("\n".join(predictions))
        dataset = Kitti2DBox(
            {
                "GT_FOLDER": directory,
                "TRACKERS_FOLDER": directory,
                "TRACKERS_TO_EVAL": ["model"],
                "TRACKER_SUB_FOLDER": "data",
                "PRINT_CONFIG": False,
            }
        )
        raw = dataset.get_raw_seq_data("model", "0000")
        data = dataset.get_preprocessed_seq_data(raw, category.lower())
    pred = []
    ignored = []
    reasons = []
    for i, frame in enumerate(frames):
        selected = [int(ix) for ix in data["tracker_confidences"][i]]
        pred.append([frame["tracks"][k] for k in selected])
        classes = raw["gt_classes"][i]
        main = dataset.class_name_to_class_id[category.lower()]
        distractor = dataset.class_name_to_class_id[
            "van" if category == "Car" else "person"
        ]
        relevant = np.flatnonzero(np.isin(classes, [main, distractor]))
        scores = raw["similarity_scores"][i][relevant]
        gated = np.where(scores >= 0.5 - np.finfo(float).eps, scores, 0.0)
        row, col = linear_sum_assignment(-gated)
        linked = {
            int(raw["tracker_confidences"][i][b]): relevant[a]
            for a, b in zip(row, col, strict=True)
            if gated[a, b] > 0
        }
        for k, tr in enumerate(frame["tracks"]):
            if tr["category"] == category and k not in selected:
                ignored.append([i, tr["id"]])
                if k in linked:
                    idx = linked[k]
                    extra = raw["gt_extras"][i]
                    reason = (
                        "distractor"
                        if classes[idx] == distractor
                        else (
                            "occluded" if extra["occlusion"][idx] > 2 else "truncated"
                        )
                    )
                else:
                    reason = (
                        "height" if tr["bbox"][3] - tr["bbox"][1] <= 25 else "DontCare"
                    )
                reasons.append(reason)
        for objects, key in [(gt[i], "gt_dets"), (pred[i], "tracker_dets")]:
            boxes = np.array([o["bbox"] for o in objects]).reshape(-1, 4)
            if not np.array_equal(boxes, data[key][i]):
                raise ValueError("TrackEval source alignment mismatch")
    return data, gt, pred, ignored, reasons


def score(data: dict) -> dict:
    config = {"PRINT_CONFIG": False, "THRESHOLD": 0.5}
    hota = HOTA().eval_sequence(data)
    identity = Identity(config.copy()).eval_sequence(data)
    clear = CLEAR(config.copy()).eval_sequence(data)
    result = {key: float(np.mean(hota[key]) * 100) for key in ("HOTA", "DetA", "AssA")}
    result.update(
        {key: int(clear[key]) for key in ("IDSW", "Frag", "CLR_FP", "CLR_FN", "CLR_TP")}
    )
    result.update(
        IDF1=float(identity["IDF1"] * 100),
        gt=int(data["num_gt_dets"]),
        pred=int(data["num_tracker_dets"]),
        HOTA_by_alpha=(100 * hota["HOTA"]).tolist(),
    )
    return result


def evaluate(
    frames: list[dict],
    labels: Path,
    category: str = "Car",
    horizons: tuple = (1.0, 2.0),
    outages: tuple = (),
) -> dict:
    data, gt, pred, ignored, reasons = prepare(frames, labels, category)
    spatial = dict(
        data, similarity_scores=[overlaps(g, p) for g, p in zip(gt, pred, strict=True)]
    )
    matches = []
    for t, similarity in enumerate(spatial["similarity_scores"]):
        rows, cols = linear_sum_assignment(
            -np.where(similarity >= 0.25, similarity, 0.0)
        )
        for i, j in zip(rows, cols):
            if similarity[i, j] >= 0.25:
                matches.append(
                    {
                        "frame": t,
                        "gt": gt[t][i]["id"],
                        "track": pred[t][j]["id"],
                        "iou": float(similarity[i, j]),
                        "error": np.subtract(
                            pred[t][j]["center"], gt[t][i]["center"]
                        ).tolist(),
                    }
                )
    return {
        "2d": score(data),
        "3d": score(spatial),
        "matches": matches,
        "ignored_prediction_ids": ignored,
        "ignore_reasons": reasons,
        "diagnostics": diagnose(frames, gt, pred, matches, horizons, outages),
    }


def diagnose(
    frames: list, gt: list, pred: list, matches: list, horizons: tuple, outages: tuple
) -> dict:
    times = np.array([f["t"] for f in frames])
    target = {(i, g["id"]): g for i, rows in enumerate(gt) for g in rows}
    tracks = {(i, tr["id"]): tr for i, rows in enumerate(pred) for tr in rows}
    owner = {(m["frame"], m["gt"]): m["track"] for m in matches}
    errors = np.array([m["error"] for m in matches]).reshape(-1, 3)

    def average(values):
        return float(np.mean(values)) if len(values) else None

    result = {
        "eligible": len(target),
        "matched": len(matches),
        "missed": len(target) - len(matches),
        "coverage": len(matches) / len(target) if target else None,
        "xyz_rmse_m": np.sqrt(np.mean(errors**2, axis=0)).tolist()
        if len(errors)
        else None,
        "position_rmse_m": float(np.sqrt(np.mean(np.sum(errors**2, axis=1))))
        if len(errors)
        else None,
    }
    eligible = retained = wrong = 0
    for i, gid in target:
        previous = owner.get((i - 1, gid))
        if previous is None:
            continue
        eligible += 1
        current = owner.get((i, gid))
        retained += int(current == previous)
        wrong += int(current is not None and current != previous)
    result.update(
        one_step_survival=retained / eligible if eligible else None,
        survival_denominator=eligible,
        adjacent_switches=wrong,
    )
    recovery = []
    for start, end in outages:
        if not 0 <= start < end:
            raise ValueError("invalid outage")
        pre = int(times.searchsorted(start - 1e-7)) - 1
        post = int(times.searchsorted(end - 1e-7))
        stop = int(times.searchsorted(end + 1 - 1e-7))
        if pre < 0 or post >= len(times) or times[-1] < end + 0.9 - 1e-6:
            continue
        for obj in gt[pre]:
            gid = obj["id"]
            old = owner.get((pre, gid))
            if old is None or not all((i, gid) in target for i in range(pre, stop)):
                continue
            found = [(i, owner[i, gid]) for i in range(post, stop) if (i, gid) in owner]
            same = [i for i, tr in found if tr == old]
            recovery.append(
                {
                    "start": start,
                    "end": end,
                    "gt": gid,
                    "original": old,
                    "recovered_s": float(times[same[0]] - end) if same else None,
                    "wrong_first": bool(found and found[0][1] != old),
                    "unmatched": not found,
                }
            )
    delays = [r["recovered_s"] for r in recovery if r["recovered_s"] is not None]
    result.update(
        recovery=recovery,
        unrecovered=len(recovery) - len(delays),
        recovery_rate=len(delays) / len(recovery) if recovery else None,
        wrong_first=sum(r["wrong_first"] for r in recovery),
        mean_delay_s=average(delays),
    )
    forecasts = {}
    offsets = {round(float(t), 6): i for i, t in enumerate(times)}
    for h in horizons:
        if h <= 0:
            raise ValueError("positive horizons required")
        count = 0
        ade = []
        fde = []
        hold_ade = []
        hold_fde = []
        for i, gid in target:
            final = offsets.get(round(float(times[i] + h), 6))
            if final is None or not all(
                (j, gid) in target for j in range(i + 1, final + 1)
            ):
                continue
            count += 1
            track = tracks.get((i, owner.get((i, gid))), {})
            pred = track.get("forecast", {})
            if not pred:
                continue
            origin = (np.asarray(frames[i]["pose"]) @ np.r_[track["center"], 1.0])[:3]
            hold = []
            distances = []
            for j in range(i + 1, final + 1):
                key = str(round(float(times[j] - times[i]), 6))
                if key not in pred:
                    continue
                truth = (
                    np.asarray(frames[j]["pose"]) @ np.r_[target[j, gid]["center"], 1.0]
                )
                error = float(np.linalg.norm(np.asarray(pred[key]) - truth[:3]))
                if not np.isfinite(error):
                    raise ValueError("nonfinite forecast")
                distances.append(error)
                hold.append(float(np.linalg.norm(origin - truth[:3])))
                if j == final:
                    fde.append(error)
                    hold_fde.append(hold[-1])
            if len(distances) == final - i:
                ade.append(float(np.mean(distances)))
                hold_ade.append(float(np.mean(hold)))
        forecasts[str(float(h))] = {
            "eligible": count,
            "ade_n": len(ade),
            "fde_n": len(fde),
            "ade_m": average(ade),
            "fde_m": average(fde),
            "hold_ade_m": average(hold_ade),
            "hold_fde_m": average(hold_fde),
            "ade_coverage": len(ade) / count if count else None,
            "fde_coverage": len(fde) / count if count else None,
        }
    result["forecast"] = forecasts
    return result
