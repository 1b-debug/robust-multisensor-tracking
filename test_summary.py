from pathlib import Path

import pytest
from matrix import CONFIG, plan, read
from summarize import contrasts, resample, recovery


def test_bootstrap_weights_sequences_within_blocks():
    blocks = {"a": 1, "b": 1, "c": 2}
    r = resample({"a": 1, "b": 1, "c": 10}, blocks, 123, 10000)
    assert r["mean"] == 4 and r["ci95"] == [1, 10]
    assert r["positive"] == 3 and r["empty_draws"] == 0
    missing = resample({"c": 10}, blocks, 123, 10000)
    assert missing["nonempty_blocks"] == 1 and missing["ci95"] == [10, 10]
    assert 2200 < missing["empty_draws"] < 2800
    assert resample({}, blocks, 123, 100)["ci95"] is None


def test_event_intersection():
    def record(ids):
        events = [
            dict(start=2.0, gt=i, wrong_first=i == 2, recovered_s=None if i == 2 else 0.0)
            for i in ids
        ]
        return {"summary": {"Car": {"diagnostics": {"recovery": events}}}}

    got = recovery(
        {("0", "both20", "F"): record([1, 2]), ("0", "both20", "F24"): record([2, 3])},
        "Car",
        "both20",
    )
    assert got["gain"] == 0
    assert got["F"] == dict(
        eligible=2, common=1, unrecovered=1, rate=0.0, wrong_first=1, delay_s=None
    )


def test_registered_contrasts_with_empty_class():
    cfg = read(CONFIG)
    index = {}
    for seq, gt in (("a", 2), ("b", 0)):
        for cs, ms in plan(cfg):
            for c in cs:
                for m in ms:
                    score = 10 + int(m == "QI") + 2 * int(m.startswith("QP"))
                    index[seq, c, m] = {
                        "summary": {
                            "Car": {
                                "3d": {"gt": gt, "HOTA": score},
                                "diagnostics": {"recovery": []},
                            }
                        }
                    }
    assert len(index) == 210
    out = contrasts(index, "Car", {"a": 1, "b": 2}, cfg)
    assert out["supported"] == dict(H1=True, H2=True, H3=False, learned_tracking=True)
    assert out["primary"]["QI-F"]["sequences"] == {"a": 1}
    index["a", "joint", "F"]["summary"]["Car"]["3d"]["gt"] = 3
    with pytest.raises(ValueError, match="denominator"):
        contrasts(index, "Car", {"a": 1, "b": 2}, cfg)


def test_config_anchored_to_module():
    assert CONFIG.parent == Path(__file__).resolve().parent / "configs"
