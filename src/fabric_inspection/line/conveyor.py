"""Fabric web on a conveyor passing a line-scan camera.

Coordinates run along the direction of travel. The camera scan line sits at
``x = 0`` and the reject actuator sits ``camera_to_actuator_mm`` downstream.
A web point at distance ``p`` from the web head crosses the camera at
``p / v``. Each inspection frame is ``frame_lines`` scan lines long, so frame
``k`` covers web positions ``[k * L, (k + 1) * L)`` and is complete (fully
scanned) when its trailing edge crosses the camera.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import dataclass


@dataclass(frozen=True)
class LineGeometry:
    """Belt speed and distances that fix every timing on the line."""

    belt_speed_m_per_min: float
    pixel_pitch_mm: float = 0.25
    frame_lines: int = 256
    camera_to_actuator_mm: float = 600.0

    def __post_init__(self) -> None:
        if self.belt_speed_m_per_min <= 0:
            raise ValueError("Belt speed must be positive")
        if self.pixel_pitch_mm <= 0:
            raise ValueError("Pixel pitch must be positive")
        if self.frame_lines <= 0:
            raise ValueError("Frame length must be at least one scan line")
        if self.camera_to_actuator_mm <= self.frame_length_mm:
            raise ValueError("The actuator must sit more than one frame length downstream")

    @property
    def belt_speed_mm_per_s(self) -> float:
        return self.belt_speed_m_per_min * 1000.0 / 60.0

    @property
    def frame_length_mm(self) -> float:
        return self.frame_lines * self.pixel_pitch_mm

    @property
    def frame_period_s(self) -> float:
        """Time between two consecutive frames becoming complete."""

        return self.frame_length_mm / self.belt_speed_mm_per_s

    @property
    def transport_delay_s(self) -> float:
        """Time for a web point to travel from the camera line to the actuator."""

        return self.camera_to_actuator_mm / self.belt_speed_mm_per_s

    def time_at_camera(self, web_position_mm: float) -> float:
        return web_position_mm / self.belt_speed_mm_per_s

    def time_at_actuator(self, web_position_mm: float) -> float:
        return (web_position_mm + self.camera_to_actuator_mm) / self.belt_speed_mm_per_s

    def web_position_at_actuator(self, time_s: float) -> float:
        """Web position under the actuator at ``time_s`` (negative before the head arrives)."""

        return time_s * self.belt_speed_mm_per_s - self.camera_to_actuator_mm


@dataclass(frozen=True)
class Frame:
    """One inspection frame on the web, with its timing at the camera and actuator."""

    index: int
    image_id: str
    start_mm: float
    end_mm: float
    complete_s: float
    reaches_actuator_s: float
    leaves_actuator_s: float


class Conveyor:
    """Lays inspection images end to end on a continuous web."""

    def __init__(self, geometry: LineGeometry) -> None:
        self.geometry = geometry

    def frames(self, image_ids: Iterable[str]) -> Iterator[Frame]:
        geometry = self.geometry
        length = geometry.frame_length_mm
        for index, image_id in enumerate(image_ids):
            start = index * length
            end = start + length
            yield Frame(
                index=index,
                image_id=image_id,
                start_mm=start,
                end_mm=end,
                complete_s=geometry.time_at_camera(end),
                reaches_actuator_s=geometry.time_at_actuator(start),
                leaves_actuator_s=geometry.time_at_actuator(end),
            )
