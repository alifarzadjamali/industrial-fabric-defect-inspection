"""Line simulation that replays recorded model decisions with measured latencies.

``ReplayInspector`` returns the image score the frozen model produced for each
frame (from the committed per-image evaluation output) and draws its inference
time from latency samples measured on real hardware.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np

from fabric_inspection.line.conveyor import Conveyor, Frame, LineGeometry
from fabric_inspection.line.station import Inspection, RejectStation, StationRun


class ReplayInspector:
    def __init__(
        self, scores: Mapping[str, float], latency_samples_s: Sequence[float], seed: int = 42
    ) -> None:
        if not latency_samples_s:
            raise ValueError("Need at least one latency sample")
        self.scores = dict(scores)
        self.latency_samples_s = np.asarray(latency_samples_s, dtype=float)
        self.rng = np.random.default_rng(seed)

    def __call__(self, frame: Frame) -> Inspection:
        latency = float(self.rng.choice(self.latency_samples_s))
        return Inspection(score=self.scores[frame.image_id], latency_s=latency)


def run_line(
    geometry: LineGeometry,
    image_ids: Sequence[str],
    inspector: ReplayInspector,
    threshold: float,
    scan_time_s: float = 0.002,
    actuator_response_s: float = 0.010,
) -> StationRun:
    station = RejectStation(
        geometry,
        inspector,
        threshold=threshold,
        scan_time_s=scan_time_s,
        actuator_response_s=actuator_response_s,
    )
    frames = list(Conveyor(geometry).frames(image_ids))
    return station.run(frames)


def summarise_run(
    run: StationRun, geometry: LineGeometry, targets: Mapping[str, bool]
) -> dict[str, float | int | bool | None]:
    records = run.records
    defective = [targets[record.frame.image_id] for record in records]
    rejected = [bool(record.reject) for record in records]
    inspected = [record for record in records if record.decided_s is not None]
    response = [record.decided_s - record.frame.complete_s for record in inspected]
    waits = [
        record.started_s - record.queued_s for record in records if record.started_s is not None
    ]
    duration = records[-1].frame.leaves_actuator_s if records else 0.0
    return {
        "belt_speed_m_per_min": geometry.belt_speed_m_per_min,
        "frame_period_ms": geometry.frame_period_s * 1000,
        "frames": len(records),
        "inspected": len(inspected),
        "missed_deadlines": run.missed_deadlines,
        "deadline_met": run.missed_deadlines == 0,
        "first_fault_s": run.faults[0].time_s if run.faults else None,
        "rejected": sum(rejected),
        "fail_safe_rejects": sum(record.missed_deadline for record in records),
        "missed_defects": sum(d and not r for d, r in zip(defective, rejected, strict=True)),
        "false_rejects": sum(r and not d for d, r in zip(defective, rejected, strict=True)),
        "defective_frames": sum(defective),
        "response_p95_ms": float(np.percentile(response, 95) * 1000) if response else None,
        "queue_wait_max_ms": float(max(waits) * 1000) if waits else 0.0,
        "throughput_frames_per_s": len(records) / duration if duration else 0.0,
    }


def max_sustained_speed_m_per_min(geometry: LineGeometry, frame_latency_s: float) -> float:
    """Belt speed at which one frame period equals the given inference time."""

    if frame_latency_s <= 0:
        raise ValueError("Frame latency must be positive")
    return geometry.frame_length_mm / frame_latency_s * 60.0 / 1000.0
