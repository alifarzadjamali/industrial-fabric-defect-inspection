import json

import pytest

from fabric_inspection.line.policy import (
    candidate_thresholds,
    choose_threshold,
    load_frozen_threshold,
    operating_point,
    operating_table,
)

SCORES = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]
TARGETS = [False, False, True, False, True, True]


def test_operating_point_counts_misses_and_false_rejects() -> None:
    point = operating_point(SCORES, TARGETS, threshold=0.25)
    assert point.misses == 1
    assert point.false_rejects == 1
    assert point.miss_rate == pytest.approx(1 / 3)
    assert point.false_reject_rate == pytest.approx(1 / 3)
    assert point.expected_cost == pytest.approx(1 / 3)


def test_prevalence_reweights_the_cost() -> None:
    point = operating_point(SCORES, TARGETS, 0.25, miss_cost=10.0, prevalence=0.02)
    assert point.expected_cost == pytest.approx(10 * 0.02 / 3 + 0.98 / 3)


def test_table_spans_reject_all_to_reject_none() -> None:
    table = operating_table(SCORES, TARGETS)
    assert table[0].misses == 0 and table[0].false_reject_rate == 1.0
    assert table[-1].false_rejects == 0 and table[-1].miss_rate == 1.0
    assert len(table) == len(candidate_thresholds(SCORES)) == 7


def test_expensive_misses_push_the_threshold_down() -> None:
    cheap = choose_threshold(SCORES, TARGETS, miss_cost=1.0)
    costly = choose_threshold(SCORES, TARGETS, miss_cost=20.0)
    assert costly.threshold <= cheap.threshold
    assert costly.misses == 0


def test_rare_defects_push_the_threshold_up() -> None:
    enriched = choose_threshold(SCORES, TARGETS, miss_cost=5.0)
    rare = choose_threshold(SCORES, TARGETS, miss_cost=5.0, prevalence=0.01)
    assert rare.threshold >= enriched.threshold
    assert rare.false_rejects <= enriched.false_rejects


def test_frozen_threshold_must_come_from_validation(tmp_path) -> None:
    good = tmp_path / "good.json"
    good.write_text(
        json.dumps({"image_component_threshold": 4e-5, "selection_split": "validation"})
    )
    assert load_frozen_threshold(good) == pytest.approx(4e-5)
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"image_component_threshold": 4e-5, "selection_split": "test"}))
    with pytest.raises(ValueError):
        load_frozen_threshold(bad)


@pytest.mark.parametrize(
    "scores,targets",
    [([0.1, 0.2], [True]), ([0.1, 0.2], [True, True]), ([0.1, 0.2], [False, False])],
)
def test_invalid_inputs_are_rejected(scores, targets) -> None:
    with pytest.raises(ValueError):
        operating_point(scores, targets, 0.1)
