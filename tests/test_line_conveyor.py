import pytest

from fabric_inspection.line.conveyor import Conveyor, LineGeometry


def test_frame_period_and_transport_delay_follow_belt_speed() -> None:
    geometry = LineGeometry(
        belt_speed_m_per_min=60.0, pixel_pitch_mm=0.25, frame_lines=256, camera_to_actuator_mm=500.0
    )
    assert geometry.belt_speed_mm_per_s == pytest.approx(1000.0)
    assert geometry.frame_length_mm == pytest.approx(64.0)
    assert geometry.frame_period_s == pytest.approx(0.064)
    assert geometry.transport_delay_s == pytest.approx(0.5)


def test_frames_are_laid_end_to_end_with_consistent_timing() -> None:
    geometry = LineGeometry(belt_speed_m_per_min=60.0, camera_to_actuator_mm=500.0)
    frames = list(Conveyor(geometry).frames(["a", "b", "c"]))
    assert [frame.image_id for frame in frames] == ["a", "b", "c"]
    for previous, current in zip(frames, frames[1:], strict=False):
        assert current.start_mm == pytest.approx(previous.end_mm)
        assert current.complete_s - previous.complete_s == pytest.approx(geometry.frame_period_s)
    second = frames[1]
    assert second.complete_s == pytest.approx(0.128)
    assert second.reaches_actuator_s == pytest.approx(0.564)
    assert second.leaves_actuator_s - second.reaches_actuator_s == pytest.approx(0.064)
    assert geometry.web_position_at_actuator(second.reaches_actuator_s) == pytest.approx(64.0)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"belt_speed_m_per_min": 0.0},
        {"belt_speed_m_per_min": 10.0, "pixel_pitch_mm": 0.0},
        {"belt_speed_m_per_min": 10.0, "frame_lines": 0},
        {"belt_speed_m_per_min": 10.0, "camera_to_actuator_mm": 64.0},
    ],
)
def test_invalid_geometry_is_rejected(kwargs: dict) -> None:
    with pytest.raises(ValueError):
        LineGeometry(**kwargs)
