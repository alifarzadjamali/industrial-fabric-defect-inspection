import pytest

from fabric_inspection.line.actuator import RejectActuator
from fabric_inspection.line.conveyor import Conveyor, LineGeometry
from fabric_inspection.line.station import Inspection, RejectStation, StationState


@pytest.mark.parametrize("speed", [6.0, 25.0, 60.0, 117.0])
@pytest.mark.parametrize("scan", [0.001, 0.002, 0.005])
def test_compensated_window_covers_the_whole_frame(speed: float, scan: float) -> None:
    geometry = LineGeometry(belt_speed_m_per_min=speed, camera_to_actuator_mm=600.0)
    actuator = RejectActuator(geometry, scan_time_s=scan, response_s=0.012)
    for frame in Conveyor(geometry).frames(["a", "b", "c", "d"]):
        start, end = actuator.covered_span_mm(actuator.command_window(frame))
        assert start <= frame.start_mm + 1e-6
        assert end >= frame.end_mm - 1e-6
        # Never more than one scan of web on either side.
        slack = geometry.belt_speed_mm_per_s * scan + 1e-6
        assert frame.start_mm - start <= slack
        assert end - frame.end_mm <= slack


def test_on_command_leads_arrival_by_the_response_time() -> None:
    geometry = LineGeometry(belt_speed_m_per_min=60.0, camera_to_actuator_mm=500.0)
    actuator = RejectActuator(geometry, scan_time_s=0.001, response_s=0.020)
    frame = next(Conveyor(geometry).frames(["a"]))
    window = actuator.command_window(frame)
    assert window.on_tick == 480  # 0.5 s transport delay minus 20 ms response
    assert window.off_tick == 544


def test_output_is_on_only_inside_scheduled_windows() -> None:
    geometry = LineGeometry(belt_speed_m_per_min=60.0, camera_to_actuator_mm=500.0)
    actuator = RejectActuator(geometry, scan_time_s=0.001, response_s=0.0)
    frames = list(Conveyor(geometry).frames(["a", "b"]))
    window = actuator.schedule(frames[1])
    assert not actuator.output(window.on_tick - 1)
    assert actuator.output(window.on_tick)
    assert actuator.output(window.off_tick - 1)
    assert not actuator.output(window.off_tick)


def test_station_fires_only_for_rejected_frames() -> None:
    geometry = LineGeometry(belt_speed_m_per_min=60.0, camera_to_actuator_mm=500.0)
    scores = {"a": 0.0, "b": 0.9, "c": 0.0}

    def inspect(frame):
        return Inspection(scores[frame.image_id], 0.010)

    station = RejectStation(geometry, inspect, threshold=0.5, scan_time_s=0.002)
    run = station.run(list(Conveyor(geometry).frames(["a", "b", "c"])))
    assert [record.actuator is not None for record in run.records] == [False, True, False]
    entered = [after for _, _, after in run.transitions]
    assert entered.count(StationState.REJECT) == 1
    assert station.state is StationState.IDLE


def test_negative_response_time_is_rejected() -> None:
    geometry = LineGeometry(belt_speed_m_per_min=60.0)
    with pytest.raises(ValueError):
        RejectActuator(geometry, scan_time_s=0.002, response_s=-0.001)
