import pytest

from fabric_inspection.line.conveyor import Conveyor, Frame, LineGeometry
from fabric_inspection.line.station import Inspection, RejectStation, StationState


def constant_inspector(scores: dict[str, float], latency_s: float):
    def inspect(frame: Frame) -> Inspection:
        return Inspection(score=scores[frame.image_id], latency_s=latency_s)

    return inspect


def make_frames(geometry: LineGeometry, count: int) -> list[Frame]:
    return list(Conveyor(geometry).frames([f"f{i}" for i in range(count)]))


GEOMETRY = LineGeometry(belt_speed_m_per_min=60.0, camera_to_actuator_mm=500.0)


def test_station_decides_every_frame_in_arrival_order() -> None:
    scores = {"f0": 0.0, "f1": 0.5, "f2": 0.0}
    station = RejectStation(GEOMETRY, constant_inspector(scores, 0.010), threshold=0.1)
    run = station.run(make_frames(GEOMETRY, 3))
    assert [record.reject for record in run.records] == [False, True, False]
    started = [record.started_s for record in run.records]
    assert started == sorted(started)
    for record in run.records:
        assert record.queued_s >= record.frame.complete_s
        assert record.decided_s >= record.started_s + record.latency_s - 1e-12


def test_threshold_is_inclusive() -> None:
    station = RejectStation(GEOMETRY, constant_inspector({"f0": 0.1}, 0.0), threshold=0.1)
    assert station.run(make_frames(GEOMETRY, 1)).records[0].reject is True


def test_results_are_seen_on_the_next_scan_boundary() -> None:
    station = RejectStation(
        GEOMETRY, constant_inspector({"f0": 0.0}, 0.0051), threshold=1.0, scan_time_s=0.002
    )
    record = station.run(make_frames(GEOMETRY, 1)).records[0]
    assert record.decided_s == pytest.approx(record.started_s + 0.006)


def test_slow_inference_queues_frames_behind_the_worker() -> None:
    scores = {f"f{i}": 0.0 for i in range(4)}
    station = RejectStation(GEOMETRY, constant_inspector(scores, 0.100), threshold=1.0)
    run = station.run(make_frames(GEOMETRY, 4))
    waits = [record.started_s - record.queued_s for record in run.records]
    assert waits[0] == pytest.approx(0.0)
    assert waits[-1] > waits[1] > 0


def test_state_moves_between_idle_and_inspect() -> None:
    station = RejectStation(GEOMETRY, constant_inspector({"f0": 0.0}, 0.010), threshold=1.0)
    run = station.run(make_frames(GEOMETRY, 1))
    states = [(before, after) for _, before, after in run.transitions]
    assert states == [
        (StationState.IDLE, StationState.INSPECT),
        (StationState.INSPECT, StationState.IDLE),
    ]
    assert station.state is StationState.IDLE


def test_invalid_scan_time_is_rejected() -> None:
    with pytest.raises(ValueError):
        RejectStation(GEOMETRY, constant_inspector({}, 0.0), threshold=0.5, scan_time_s=0.0)
