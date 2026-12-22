"""Measure full-frame inspection latency for the inline reject station."""

from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path

import numpy as np
import torch

from fabric_inspection.line.latency import TilingSettings, measure_frame_latency, summarise
from fabric_inspection.models.unet import ResNet18UNet


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--height", type=int, default=256, help="Scan lines per frame")
    parser.add_argument("--width", type=int, default=4096, help="Pixels across the web")
    parser.add_argument("--devices", nargs="+", default=["cuda", "cpu"])
    parser.add_argument("--runs", type=int, default=30)
    parser.add_argument("--cpu-runs", type=int, default=10)
    parser.add_argument("--output", type=Path, default=Path("results/line/latency.json"))
    args = parser.parse_args()

    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    frame = rng.integers(0, 256, size=(args.height, args.width), dtype=np.uint8)
    tiling = TilingSettings()
    tiles = tiling.tile_count(args.height, args.width)
    report: dict = {
        "frame_shape": [args.height, args.width],
        "tiling": tiling.__dict__,
        "model": "ResNet18UNet (enhanced_v2 architecture, untrained weights)",
        "torch": torch.__version__,
        "platform": platform.platform(),
        "processor": platform.processor(),
        "devices": {},
    }
    for name in args.devices:
        if name == "cuda" and not torch.cuda.is_available():
            print("CUDA not available; skipping")
            continue
        device = torch.device(name)
        runs = args.cpu_runs if name == "cpu" else args.runs
        samples = measure_frame_latency(
            ResNet18UNet(pretrained=False), frame, device, tiling, runs=runs
        )
        entry = summarise(samples, tiles)
        entry["samples_ms"] = [round(value * 1000, 3) for value in samples]
        if name == "cuda":
            entry["name"] = torch.cuda.get_device_name(device)
        report["devices"][name] = entry
        print(name, {key: value for key, value in entry.items() if key != "samples_ms"})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
