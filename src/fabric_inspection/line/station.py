"""Scan-cycle controller for an inline inspection station.

The station runs like a PLC task: every ``scan_time_s`` it reads its inputs
(frames completed by the camera, inference results), updates its state and
writes its outputs. One inference worker handles frames in arrival order, and
its results are only seen at the next scan after they finish.

Each frame has a hard deadline: its decision must be known by the scan at
which the actuator would have to switch on for it. A frame that misses the
deadline is rejected fail-safe (it left the camera uninspected), and the
station latches FAULT and raises its line-stop output until an operator
resets it. The simulation keeps the belt running after a fault so that a
speed sweep counts every missed deadline; on a real line the stop output
would halt the drive.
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
    FAULT = "FAULT"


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
    deadline_s: float | None = None
    missed_deadline: bool = False


@dataclass(frozen=True)
class Fault:
    time_s: float
    frame_index: int
    reason: str


@dataclass
class StationRun:
    records: list[FrameRecord]
    transitions: list[tuple[float, StationState, StationState]] = field(default_factory=list)
    scans: int = 0
    faults: list[Fault] = field(default_factory=list)

    @property
    def missed_deadlines(self) -> int:
        return sum(record.missed_deadline for record in self.records)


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
        self.fault: Fault | None = None

    @property
    def line_stop(self) -> bool:
        """Output to the line drive: true while a fault is latched."""

        return self.fault is not None

    def reset(self) -> None:
        """Operator fault reset (acknowledge and clear the latch)."""

        self.fault = None
        self.state = StationState.IDLE

    def tick_of(self, time_s: float) -> int:
        """First scan at or after ``time_s``."""

        return math.ceil(time_s / self.scan_time_s - 1e-9)

    def run(self, frames: Sequence[Frame]) -> StationRun:
        if self.fault is not None:
            raise RuntimeError("Station is in FAULT; reset it before starting the line")
        self.actuator = RejectActuator(self.geometry, self.scan_time_s, self.actuator_response_s)
        records = [FrameRecord(frame) for frame in frames]
        deadline_ticks: dict[int, int] = {}
        for record in records:
            on_tick = self.actuator.command_window(record.frame).on_tick
            record.deadline_s = on_tick * self.scan_time_s
            deadline_ticks[id(record)] = on_tick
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
                if not busy.missed_deadline:
                    busy.decided_s = now
                    busy.reject = busy.score >= self.threshold
                    if busy.reject:
                        busy.actuator = self.actuator.schedule(busy.frame)
                busy = None
            # Deadline watchdog on every frame still waiting for a decision.
            pending = ([busy] if busy is not None else []) + list(queue)
            for record in pending:
                if not record.missed_deadline and tick >= deadline_ticks[id(record)]:
                    self._miss_deadline(record, now, result)
            queue = deque(record for record in queue if not record.missed_deadline)
            if busy is None and queue:
                busy = queue.popleft()
                inspection = self.inspector(busy.frame)
                busy.started_s = now
                busy.score = inspection.score
                busy.latency_s = inspection.latency_s
                busy_until = now + inspection.latency_s
            # Outputs and state summary: FAULT, then REJECT (the actuator is energised),
            # then INSPECT (work in the worker or queue), then IDLE.
            if self.fault is not None:
                state = StationState.FAULT
            elif self.actuator.output(tick):
                state = StationState.REJECT
            elif busy is not None or queue:
                state = StationState.INSPECT
            else:
                state = StationState.IDLE
            self._set_state(state, now, result)
            result.scans = tick + 1
        return result

    def _miss_deadline(self, record: FrameRecord, now: float, result: StationRun) -> None:
        record.missed_deadline = True
        record.reject = True
        record.actuator = self.actuator.schedule(record.frame)
        fault = Fault(now, record.frame.index, "inspection deadline missed")
        result.faults.append(fault)
        if self.fault is None:
            self.fault = fault

    def _set_state(self, state: StationState, now: float, result: StationRun) -> None:
        if state != self.state:
            result.transitions.append((now, self.state, state))
            self.state = state
