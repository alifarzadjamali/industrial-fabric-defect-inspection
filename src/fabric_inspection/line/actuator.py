"""Reject actuator (marker or diverter) with transport-delay compensation.

A rejected frame reaches the actuator ``camera_to_actuator_mm / v`` seconds
after it crosses the camera. The output must be switched on early by the
actuator's response time, and the controller can only switch on scan
boundaries, so the on command is rounded down and the off command rounded up.
The physical window therefore always covers the whole frame, at the cost of at
most one scan of extra web on each side.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from fabric_inspection.line.conveyor import Frame, LineGeometry


@dataclass(frozen=True)
class ActuatorWindow:
    frame_index: int
    on_tick: int
    off_tick: int


class RejectActuator:
    def __init__(self, geometry: LineGeometry, scan_time_s: float, response_s: float = 0.010):
        if response_s < 0:
            raise ValueError("Actuator response time cannot be negative")
        self.geometry = geometry
        self.scan_time_s = scan_time_s
        self.response_s = response_s
        self.windows: list[ActuatorWindow] = []

    def command_window(self, frame: Frame) -> ActuatorWindow:
        """On and off scans that make the actuator act on exactly this frame."""

        on_time = frame.reaches_actuator_s - self.response_s
        off_time = frame.leaves_actuator_s - self.response_s
        on_tick = math.floor(on_time / self.scan_time_s + 1e-9)
        off_tick = math.ceil(off_time / self.scan_time_s - 1e-9)
        return ActuatorWindow(frame.index, on_tick, off_tick)

    def schedule(self, frame: Frame) -> ActuatorWindow:
        window = self.command_window(frame)
        self.windows.append(window)
        return window

    def output(self, tick: int) -> bool:
        """Digital output state during scan ``tick``."""

        return any(window.on_tick <= tick < window.off_tick for window in self.windows)

    def covered_span_mm(self, window: ActuatorWindow) -> tuple[float, float]:
        """Web positions the actuator acts on, including its response delay."""

        start = (window.on_tick * self.scan_time_s) + self.response_s
        end = (window.off_tick * self.scan_time_s) + self.response_s
        return (
            self.geometry.web_position_at_actuator(start),
            self.geometry.web_position_at_actuator(end),
        )
