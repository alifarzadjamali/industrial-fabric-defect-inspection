import pytest

from fabric_inspection.line.conveyor import Conveyor, LineGeometry
from fabric_inspection.line.station import Inspection, RejectStation, StationState

GEOMETRY = LineGeometry(belt_speed_m_per_min=60.0, camera_to_actuator_mm=500.0)


def station_with_latency(latency_s: float, score: float = 0.0) -> RejectStation:
    return RejectStation(
        GEOMETRY, lambda frame: Inspection(score, latency_s), threshold=0.5, scan_time_s=0.002
    )


def frames(count: int):
    return list(Conveyor(GEOMETRY).frames([f"f{i}" for i in range(count)]))


def test_fast_inference_meets_every_deadline() -> None:
    station = station_with_latency(0.030)
    run = station.run(frames(10))
    assert run.missed_deadlines == 0
    assert not run.faults
    assert not station.line_stop
    for record in run.records:
        assert record.decided_s <= record.deadline_s


def test_deadline_is_the_actuator_on_command() -> None:
    station = station_with_latency(0.0)
    record = station.run(frames(1)).records[0]
    # 0.5 s transport delay, 10 ms actuator response, 2 ms scans.
    assert record.deadline_s == pytest.approx(0.490)


def test_single_slow_inference_faults_and_rejects_fail_safe() -> None:
    station = station_with_latency(0.600)
    run = station.run(frames(1))
    record = run.records[0]
    assert record.missed_deadline
    assert record.reject is True
    assert record.decided_s is None
    assert record.actuator is not None
    assert run.faults[0].frame_index == 0
    assert station.state is StationState.FAULT
    assert station.line_stop


def test_backlog_from_sustained_slow_inference_misses_later_frames() -> None:
    # 80 ms per frame against a 64 ms frame period: the queue grows until frames go stale.
    station = station_with_latency(0.080)
    run = station.run(frames(60))
    missed = [record.missed_deadline for record in run.records]
    assert not missed[0]
    assert any(missed)
    first_miss = missed.index(True)
    assert all(not flag for flag in missed[:first_miss])
    assert run.faults[0].frame_index == first_miss


def test_fault_latches_until_reset() -> None:
    station = station_with_latency(0.600)
    station.run(frames(1))
    with pytest.raises(RuntimeError):
        station.run(frames(1))
    station.reset()
    assert not station.line_stop
    assert station.state is StationState.IDLE
    station.inspector = lambda frame: Inspection(0.0, 0.010)
    assert station.run(frames(3)).missed_deadlines == 0
