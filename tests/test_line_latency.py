import numpy as np
import pytest
import torch
from torch import nn

from fabric_inspection.line.latency import (
    TilingSettings,
    inspect_frame,
    measure_frame_latency,
    summarise,
)


class ConstantLogitModel(nn.Module):
    def __init__(self, logit: float) -> None:
        super().__init__()
        self.logit = logit

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return torch.full(
            (inputs.shape[0], 1, inputs.shape[2], inputs.shape[3]), self.logit, device=inputs.device
        )


TILING = TilingSettings(image_size=32, tile_size=16, overlap=8, batch_size=4, mixed_precision=False)


def test_tile_count_matches_overlapping_grid() -> None:
    assert TilingSettings().tile_count(256, 4096) == 3 * 63
    assert TILING.tile_count(16, 16) == 1
    assert TILING.tile_count(20, 16) == 2


def test_inspect_frame_scores_full_and_empty_masks() -> None:
    image = np.zeros((24, 40), dtype=np.uint8)
    device = torch.device("cpu")
    assert inspect_frame(ConstantLogitModel(10.0), image, device, TILING, 0.5) == 1.0
    assert inspect_frame(ConstantLogitModel(-10.0), image, device, TILING, 0.5) == 0.0


def test_measure_returns_one_sample_per_run() -> None:
    image = np.zeros((24, 40), dtype=np.uint8)
    samples = measure_frame_latency(
        ConstantLogitModel(0.0), image, torch.device("cpu"), TILING, runs=3, warmup=1
    )
    assert len(samples) == 3
    assert all(value > 0 for value in samples)
    summary = summarise(samples, TILING.tile_count(24, 40))
    assert summary["runs"] == 3
    assert summary["frame_max_ms"] >= summary["frame_p50_ms"]


def test_measure_rejects_zero_runs() -> None:
    with pytest.raises(ValueError):
        measure_frame_latency(
            ConstantLogitModel(0.0), np.zeros((8, 8), np.uint8), torch.device("cpu"), TILING, runs=0
        )
