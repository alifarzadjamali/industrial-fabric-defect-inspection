"""Scan-cycle controller for an inline inspection station.

The station runs like a PLC task: every ``scan_time_s`` it reads its inputs
(frames completed by the camera, inference results), updates its state and
writes its outputs. One inference worker handles frames in arrival order, and
its results are only seen at the next scan after they finish.
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from enum import Enum

from fabric_inspection.line.actuator import ActuatorWindow, RejectActuator
from fabric_inspection.line.conveyor import Frame, LineGeometry


class StationState(str, Enum):
    IDLE = "IDLE"
    INSPECT = "INSPECT"
    REJECT = "REJECT"


@dataclass(frozen=True)
class Inspection:
    """Model output for one frame: the image-level score and how long inference took."""

    score: float
    latency_s: float

    def __post_init__(self) -> None:
        if self.latency_s < 0:
            raise ValueError("Inference latency cannot be negative")


Inspector = Callable[[Frame], Inspection]


@dataclass
class FrameRecord:
    frame: Frame
    queued_s: float | None = None
    started_s: float | None = None
    decided_s: float | None = None
    score: float | None = None
    latency_s: float | None = None
    reject: bool | None = None
    actuator: ActuatorWindow | None = None


@dataclass
class StationRun:
    records: list[FrameRecord]
    transitions: list[tuple[float, StationState, StationState]] = field(default_factory=list)
    scans: int = 0


class RejectStation:
    """Inspects frames as they leave the camera and decides which ones to reject."""

    def __init__(
        self,
        geometry: LineGeometry,
        inspector: Inspector,
        threshold: float,
        scan_time_s: float = 0.002,
        actuator_response_s: float = 0.010,
    ) -> None:
        if scan_time_s <= 0:
            raise ValueError("Scan time must be positive")
        self.geometry = geometry
        self.inspector = inspector
        self.threshold = threshold
        self.scan_time_s = scan_time_s
        self.actuator_response_s = actuator_response_s
        self.actuator = RejectActuator(geometry, scan_time_s, actuator_response_s)
        self.state = StationState.IDLE

    def tick_of(self, time_s: float) -> int:
        """First scan at or after ``time_s``."""

        return math.ceil(time_s / self.scan_time_s - 1e-9)

    def run(self, frames: Sequence[Frame]) -> StationRun:
        self.actuator = RejectActuator(self.geometry, self.scan_time_s, self.actuator_response_s)
        records = [FrameRecord(frame) for frame in frames]
        result = StationRun(records)
        if not records:
            return result
        queue: deque[FrameRecord] = deque()
        busy: FrameRecord | None = None
        busy_until = 0.0
        next_arrival = 0
        end_tick = self.tick_of(frames[-1].leaves_actuator_s) + 2
        for tick in range(end_tick + 1):
            now = tick * self.scan_time_s
            # Inputs: frame-complete signals from the camera.
            while next_arrival < len(records) and records[next_arrival].frame.complete_s <= now:
                record = records[next_arrival]
                record.queued_s = now
                queue.append(record)
                next_arrival += 1
            # Inference worker: collect a finished result, then start the next frame.
            if busy is not None and now >= busy_until:
                busy.decided_s = now
                busy.reject = busy.score >= self.threshold
                if busy.reject:
                    busy.actuator = self.actuator.schedule(busy.frame)
                busy = None
            if busy is None and queue:
                busy = queue.popleft()
                inspection = self.inspector(busy.frame)
                busy.started_s = now
                busy.score = inspection.score
                busy.latency_s = inspection.latency_s
                busy_until = now + inspection.latency_s
            # Outputs. REJECT takes priority because it drives a physical output.
            if self.actuator.output(tick):
                state = StationState.REJECT
            elif busy is not None or queue:
                state = StationState.INSPECT
            else:
                state = StationState.IDLE
            self._set_state(state, now, result)
            result.scans = tick + 1
        return result

    def _set_state(self, state: StationState, now: float, result: StationRun) -> None:
        if state != self.state:
            result.transitions.append((now, self.state, state))
            self.state = state
