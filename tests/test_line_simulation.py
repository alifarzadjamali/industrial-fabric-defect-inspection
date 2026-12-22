import pytest

from fabric_inspection.line.conveyor import LineGeometry
from fabric_inspection.line.simulation import (
    ReplayInspector,
    max_sustained_speed_m_per_min,
    run_line,
    summarise_run,
)

SCORES = {"n1": 0.0, "d1": 0.01, "n2": 0.002, "d2": 0.0}
TARGETS = {"n1": False, "d1": True, "n2": False, "d2": True}
IDS = ["n1", "d1", "n2", "d2"] * 5


def test_slow_line_inspects_everything_and_matches_offline_decisions() -> None:
    geometry = LineGeometry(belt_speed_m_per_min=10.0)
    inspector = ReplayInspector(SCORES, [0.150])
    run = run_line(geometry, IDS, inspector, threshold=0.001)
    summary = summarise_run(run, geometry, TARGETS)
    assert summary["deadline_met"]
    assert summary["inspected"] == len(IDS)
    # Offline: d2 is missed (score 0) and n2 is a false reject, five times each.
    assert summary["missed_defects"] == 5
    assert summary["false_rejects"] == 5
    assert summary["fail_safe_rejects"] == 0


def test_fast_line_faults_and_rejects_uninspected_frames() -> None:
    geometry = LineGeometry(belt_speed_m_per_min=60.0)
    inspector = ReplayInspector(SCORES, [0.150])
    summary = summarise_run(run_line(geometry, IDS * 5, inspector, 0.001), geometry, TARGETS)
    assert not summary["deadline_met"]
    assert summary["fail_safe_rejects"] == summary["missed_deadlines"] > 0
    assert summary["inspected"] + summary["fail_safe_rejects"] == summary["frames"]
    assert summary["first_fault_s"] is not None


def test_replay_inspector_draws_only_measured_latencies() -> None:
    inspector = ReplayInspector({"a": 0.5}, [0.1, 0.2], seed=1)
    geometry = LineGeometry(belt_speed_m_per_min=10.0)
    run = run_line(geometry, ["a"] * 10, inspector, threshold=1.0)
    assert {round(record.latency_s, 3) for record in run.records} <= {0.1, 0.2}


def test_max_sustained_speed() -> None:
    geometry = LineGeometry(belt_speed_m_per_min=10.0)  # 64 mm frames
    assert max_sustained_speed_m_per_min(geometry, 0.064) == pytest.approx(60.0)
    with pytest.raises(ValueError):
        max_sustained_speed_m_per_min(geometry, 0.0)
    with pytest.raises(ValueError):
        ReplayInspector({}, [])
