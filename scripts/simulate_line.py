"""Run the inline reject-station simulation on the locked final holdout.

Decisions come from the frozen enhanced_v2 model outputs already committed in
the evaluation results; inference times come from the latency benchmark.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import yaml

from fabric_inspection.line.conveyor import LineGeometry
from fabric_inspection.line.policy import choose_threshold, load_frozen_threshold, operating_point
from fabric_inspection.line.policy import operating_table as build_table
from fabric_inspection.line.simulation import (
    ReplayInspector,
    max_sustained_speed_m_per_min,
    run_line,
    summarise_run,
)


def load_split(directory: Path, name: str) -> pd.DataFrame:
    frame = pd.read_csv(directory / f"{name}_per_image.csv")
    return frame.sort_values("image_id", ignore_index=True)


def policy_tables(config: dict, validation: pd.DataFrame, holdout: pd.DataFrame, frozen: float):
    val_scores = validation["largest_component_fraction"].tolist()
    val_targets = validation["target_defective"].tolist()
    test_scores = holdout["largest_component_fraction"].tolist()
    test_targets = holdout["target_defective"].tolist()
    sample_rate = float(validation["target_defective"].mean())
    rows = []
    for prevalence_setting in config["policy"]["prevalences"]:
        prevalence = sample_rate if prevalence_setting == "sample" else float(prevalence_setting)
        for miss_cost in config["policy"]["miss_costs"]:
            chosen = choose_threshold(val_scores, val_targets, miss_cost, 1.0, prevalence)
            on_test = operating_point(
                test_scores, test_targets, chosen.threshold, miss_cost, 1.0, prevalence
            )
            rows.append(
                {
                    "miss_cost": miss_cost,
                    "prevalence": round(prevalence, 4),
                    "threshold": chosen.threshold,
                    "validation_miss_rate": chosen.miss_rate,
                    "validation_false_reject_rate": chosen.false_reject_rate,
                    "holdout_misses": on_test.misses,
                    "holdout_false_rejects": on_test.false_rejects,
                    "holdout_miss_rate": on_test.miss_rate,
                    "holdout_false_reject_rate": on_test.false_reject_rate,
                    "holdout_expected_cost": on_test.expected_cost,
                }
            )
    frozen_test = operating_point(test_scores, test_targets, frozen)
    curve = pd.DataFrame(point.as_dict() for point in build_table(val_scores, val_targets))
    return pd.DataFrame(rows), curve, frozen_test


def speed_sweep(config, holdout, latency_ms, speeds, threshold, passes):
    scores = dict(zip(holdout["image_id"], holdout["largest_component_fraction"], strict=True))
    targets = dict(zip(holdout["image_id"], holdout["target_defective"], strict=True))
    image_ids = holdout["image_id"].tolist() * passes
    rows = []
    for speed in speeds:
        geometry = LineGeometry(belt_speed_m_per_min=float(speed), **config["geometry"])
        inspector = ReplayInspector(scores, [value / 1000 for value in latency_ms], config["seed"])
        run = run_line(geometry, image_ids, inspector, threshold, **config["station"])
        rows.append(summarise_run(run, geometry, targets))
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/line.yaml"))
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    evaluation_dir = Path(config["evaluation_dir"])
    output_dir = Path(config["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    frozen = load_frozen_threshold(evaluation_dir / "frozen_thresholds.json")
    validation = load_split(evaluation_dir, "validation")
    holdout = load_split(evaluation_dir, "final_test")
    latency = json.loads(Path(config["latency_file"]).read_text(encoding="utf-8"))

    choices, curve, frozen_test = policy_tables(config, validation, holdout, frozen)
    choices.to_csv(output_dir / "policy_choices.csv", index=False)
    curve.to_csv(output_dir / "validation_operating_points.csv", index=False)

    summary = {
        "frozen_threshold": frozen,
        "frozen_threshold_on_holdout": frozen_test.as_dict(),
        "geometry": config["geometry"],
        "station": config["station"],
        "passes": config["passes"],
        "frames_per_pass": len(holdout),
        "devices": {},
    }
    reference = LineGeometry(belt_speed_m_per_min=1.0, **config["geometry"])
    for device, speeds_key in (
        ("cuda", "belt_speeds_m_per_min"),
        ("cpu", "cpu_belt_speeds_m_per_min"),
    ):
        if device not in latency["devices"]:
            continue
        stats = latency["devices"][device]
        sweep = speed_sweep(
            config, holdout, stats["samples_ms"], config[speeds_key], frozen, config["passes"]
        )
        sweep.insert(0, "device", device)
        sweep.to_csv(output_dir / f"speed_sweep_{device}.csv", index=False)
        met = sweep.loc[sweep["deadline_met"], "belt_speed_m_per_min"]
        summary["devices"][device] = {
            "frame_p50_ms": stats["frame_p50_ms"],
            "frame_max_ms": stats["frame_max_ms"],
            "max_sustained_speed_at_p50_m_per_min": max_sustained_speed_m_per_min(
                reference, stats["frame_p50_ms"] / 1000
            ),
            "max_sustained_speed_at_max_m_per_min": max_sustained_speed_m_per_min(
                reference, stats["frame_max_ms"] / 1000
            ),
            "highest_simulated_speed_without_fault_m_per_min": (
                float(met.max()) if not met.empty else None
            ),
        }
        print(sweep.drop(columns=["device"]).to_string(index=False))
    (output_dir / "simulation.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(choices.to_string(index=False))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
