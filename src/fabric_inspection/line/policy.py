"""Reject decision policy: threshold choice from the cost of misses and false rejects.

The image-level score is the largest connected defect component as a fraction
of the frame, the same score the evaluation uses. A frame is rejected when the
score is at or above the threshold.

The expected cost per inspected frame at a threshold is

    cost = c_miss * p * miss_rate + c_false_reject * (1 - p) * false_reject_rate

where ``p`` is the defect prevalence on the line. Evaluation sets are enriched
with defects, so ``p`` should be the production rate, not the sample rate.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np


def load_frozen_threshold(path: str | Path) -> float:
    """Image threshold chosen on the validation split by the evaluation pipeline."""

    with Path(path).open(encoding="utf-8") as handle:
        frozen = json.load(handle)
    if frozen.get("selection_split") not in (None, "validation"):
        raise ValueError("Frozen threshold was not selected on the validation split")
    return float(frozen["image_component_threshold"])


@dataclass(frozen=True)
class OperatingPoint:
    threshold: float
    misses: int
    false_rejects: int
    miss_rate: float
    false_reject_rate: float
    expected_cost: float

    def as_dict(self) -> dict[str, float | int]:
        return asdict(self)


def _validate(scores: Sequence[float], targets: Sequence[bool]) -> tuple[np.ndarray, np.ndarray]:
    score_array = np.asarray(scores, dtype=float)
    target_array = np.asarray(targets, dtype=bool)
    if score_array.shape != target_array.shape or score_array.ndim != 1:
        raise ValueError("Scores and targets must be one-dimensional and the same length")
    if not target_array.any() or target_array.all():
        raise ValueError("Need both defective and normal frames to compute rates")
    return score_array, target_array


def operating_point(
    scores: Sequence[float],
    targets: Sequence[bool],
    threshold: float,
    miss_cost: float = 1.0,
    false_reject_cost: float = 1.0,
    prevalence: float | None = None,
) -> OperatingPoint:
    score_array, target_array = _validate(scores, targets)
    if miss_cost < 0 or false_reject_cost < 0:
        raise ValueError("Costs cannot be negative")
    rate = float(target_array.mean()) if prevalence is None else prevalence
    if not 0.0 <= rate <= 1.0:
        raise ValueError("Prevalence must be between 0 and 1")
    reject = score_array >= threshold
    misses = int((target_array & ~reject).sum())
    false_rejects = int((~target_array & reject).sum())
    miss_rate = misses / int(target_array.sum())
    false_reject_rate = false_rejects / int((~target_array).sum())
    cost = miss_cost * rate * miss_rate + false_reject_cost * (1.0 - rate) * false_reject_rate
    return OperatingPoint(threshold, misses, false_rejects, miss_rate, false_reject_rate, cost)


def candidate_thresholds(scores: Sequence[float]) -> list[float]:
    """Every distinct decision on the given scores: each unique score, plus reject-nothing."""

    unique = sorted({float(score) for score in scores})
    above = np.nextafter(unique[-1], np.inf) if unique else 1.0
    return [*unique, float(above)]


def operating_table(
    scores: Sequence[float],
    targets: Sequence[bool],
    miss_cost: float = 1.0,
    false_reject_cost: float = 1.0,
    prevalence: float | None = None,
) -> list[OperatingPoint]:
    return [
        operating_point(scores, targets, threshold, miss_cost, false_reject_cost, prevalence)
        for threshold in candidate_thresholds(scores)
    ]


def choose_threshold(
    scores: Sequence[float],
    targets: Sequence[bool],
    miss_cost: float,
    false_reject_cost: float = 1.0,
    prevalence: float | None = None,
) -> OperatingPoint:
    """Lowest expected cost; ties go to fewer misses, then to the higher threshold."""

    table = operating_table(scores, targets, miss_cost, false_reject_cost, prevalence)
    return min(table, key=lambda point: (point.expected_cost, point.misses, -point.threshold))
