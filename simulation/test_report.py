from .report import timing_columns


def test_percentile_axis_precedes_module():
    values = timing_columns({"cold_ms": [80, 90], "p50_p95_ms": [[1, 2], [5, 8]]})
    assert values["planning_p50_ms"] == 2
    assert values["sensing_tracking_p95_ms"] == 5
    assert values["planning_cold_ms"] == 90
