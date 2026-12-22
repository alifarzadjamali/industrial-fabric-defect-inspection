"""Wall-clock latency of one full-frame inspection on the inline station.

A frame decision needs the tiled U-Net probability map, the segmentation
threshold and the largest connected component, so all three are timed
together. Latency depends on the network shape and tiling, not on the trained
weights, so it can be measured without the dataset or a checkpoint.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from fabric_inspection.evaluation.model_evaluator import largest_component_fraction
from fabric_inspection.inference.tiling import predict_grayscale_image


@dataclass(frozen=True)
class TilingSettings:
    image_size: int = 256
    tile_size: int = 128
    overlap: int = 64
    batch_size: int = 24
    mixed_precision: bool = True

    def tile_count(self, height: int, width: int) -> int:
        stride = self.tile_size - self.overlap

        def starts(length: int) -> int:
            values = list(range(0, max(length - self.tile_size, 0) + 1, stride))
            edge = max(length - self.tile_size, 0)
            return len(values) + (values[-1] != edge)

        return starts(height) * starts(width)


def inspect_frame(
    model: nn.Module,
    image: np.ndarray,
    device: torch.device,
    tiling: TilingSettings,
    segmentation_threshold: float,
) -> float:
    """Image-level score for one frame: largest defect component as a fraction of the frame."""

    probability = predict_grayscale_image(
        model,
        image,
        device,
        image_size=tiling.image_size,
        batch_size=tiling.batch_size,
        mixed_precision=tiling.mixed_precision,
        tile_size=tiling.tile_size,
        overlap=tiling.overlap,
    )
    return largest_component_fraction(probability >= segmentation_threshold)


def _synchronise(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def measure_frame_latency(
    model: nn.Module,
    image: np.ndarray,
    device: torch.device,
    tiling: TilingSettings,
    segmentation_threshold: float = 0.03,
    runs: int = 30,
    warmup: int = 3,
) -> list[float]:
    """Seconds per frame for ``runs`` repeated inspections after ``warmup`` untimed ones."""

    if runs <= 0 or warmup < 0:
        raise ValueError("Need at least one timed run and a non-negative warm-up")
    model = model.to(device).eval()
    for _ in range(warmup):
        inspect_frame(model, image, device, tiling, segmentation_threshold)
    _synchronise(device)
    samples = []
    for _ in range(runs):
        start = time.perf_counter()
        inspect_frame(model, image, device, tiling, segmentation_threshold)
        _synchronise(device)
        samples.append(time.perf_counter() - start)
    return samples


def summarise(samples: list[float], tiles_per_frame: int) -> dict[str, float]:
    values = np.asarray(samples, dtype=float)
    return {
        "runs": int(values.size),
        "tiles_per_frame": tiles_per_frame,
        "frame_mean_ms": float(values.mean() * 1000),
        "frame_p50_ms": float(np.percentile(values, 50) * 1000),
        "frame_p95_ms": float(np.percentile(values, 95) * 1000),
        "frame_max_ms": float(values.max() * 1000),
        "tile_mean_ms": float(values.mean() * 1000 / tiles_per_frame),
    }
