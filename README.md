# Industrial Fabric Defect Inspection

[![CI](https://github.com/alifarzadjamali/industrial-fabric-defect-inspection/actions/workflows/ci.yml/badge.svg)](https://github.com/alifarzadjamali/industrial-fabric-defect-inspection/actions/workflows/ci.yml)

The original code and documentation are available under the [MIT License](LICENSE). Figures that show AITEX fabric images are derived from the [AFID dataset](https://www.aitex.es/afid/) and are not relicensed as MIT; check the source terms before reusing them.

This project finds defects in woven fabric and marks the affected pixels. Pass in a grayscale
inspection image and the model returns a probability map for the suspected defect area. It can
flag a potentially defective roll and show an operator where to look.

I built the project around the public AITEX Fabric Image Database as a practical study of a much
larger problem: how far can a small, reproducible vision system get toward automated textile
inspection? The results are promising, but the system remains a research prototype. It is not
ready to replace a production quality-control system.

## What it shows

- **Segmentation:** a U-Net with a ResNet-18 encoder and overlapping tiled inference, against a classical texture baseline.
- **Leakage control:** splits by source image and a second, locked 38-image holdout for the improved model.
- **From model to line:** a simulated conveyor station with a scan-cycle state machine, actuator delay compensation and a fail-safe on missed deadlines.
- **Measured limits:** inference latency gives a maximum belt speed of 24.5 m/min on the GPU, and reject thresholds are compared by cost and defect rate.

## Example inspection results

![Enhanced model inspection examples](docs/figures/enhanced_inspection_examples.png)

The model marks defects at pixel level. The first row shows a strong localisation; the second is
a difficult broken-yarn example that the model misses. In the overlays, pink is the predicted
defect area and the green outline is the human annotation. Each view is cropped from the original
long fabric strip so the defect remains visible on a GitHub page.

## Results at a glance

Phase 4 analysis showed that the first U-Net struggled with tiny defects, tile boundaries,
rotation, and recurring texture features on several fabrics. The enhanced pipeline responds to
those specific problems with smaller source crops, stronger augmentation, small-defect sampling,
hard-negative sampling, focal-plus-Dice loss, and overlapping weighted inference.

Because the original test set had already been examined during error analysis, I did not reuse it
to claim an improvement. Instead, I locked a new 38-image final holdout and trained a fresh
reference model and the enhanced model without those images.

| Final-holdout metric | Fresh reference | Enhanced model |
| --- | ---: | ---: |
| Dice | 0.2589 | **0.5321** |
| IoU | 0.1487 | **0.3625** |
| Pixel precision | 0.1576 | **0.3820** |
| Pixel recall | 0.7246 | **0.8765** |
| Image precision | **0.7778** | 0.6875 |
| Image recall | 0.4375 | **0.6875** |
| Image-level F1 | 0.5600 | **0.6875** |
| Image-level ROC-AUC | 0.7074 | **0.8778** |

Dice and IoU measure how closely the predicted defect area overlaps the annotation; higher is
better. Pixel recall measures how much of the annotated damage was found. Image-level F1 balances
missed defective images against false alarms.

The enhanced model more than doubled Dice and reduced missed defective images from nine to five.
It also raised false alarms from two images to five, so its stronger recall comes with a real
operational trade-off. The [final report](docs/enhanced_final_results.md) contains the complete
comparison, and the [evaluation protocol](docs/enhanced_evaluation_protocol.md) explains how the
replacement holdout was protected.

## Project motivation

This independent portfolio project was inspired by a public Upwork specification posted in
September 2026 for a camera-based fabric defect detection system for industrial textile
inspection. The implementation uses public data and was not commissioned by or affiliated with
the original client.

Original freelance specification: [Fabric Defect Detection System Development on Upwork](https://www.upwork.com/freelance-jobs/apply/Fabric-Defect-Detection-System-Development_~022097042475088688180/)

## What is in the repository?

The work covers the complete experiment, not just model training:

- dataset download, integrity checks, mask matching, and duplicate checks;
- source-image-level splitting so patches from one image cannot leak across splits;
- a classical texture baseline to establish a meaningful lower bound;
- a compact U-Net with a pretrained ResNet-18 encoder;
- validation-only checkpoint and threshold selection;
- full-resolution tiled inference and pixel-level reconstruction;
- error analysis across defect size, fabric type, and controlled image perturbations;
- a second, locked evaluation protocol for testing the improvements fairly.

The dataset and trained checkpoints are intentionally excluded from Git. They are reproducible
locally, while the code, configurations, split lock, metrics, and reports are versioned.

## How the model works

AITEX images are long, narrow strips, while the network expects square inputs. During training,
the pipeline cuts each strip into crops after the source images have been assigned to a split.
Positive crops are sampled more often because defect pixels make up well below one percent of the
dataset.

The enhanced model views a 128 x 128 source region enlarged to 256 x 256. This gives very small
defects more pixels inside the network. At inference time, neighbouring tiles overlap by 50% and
are blended with centre weighting. The overlap avoids abrupt seams and gives each location more
than one view. A U-Net decoder then combines fine spatial detail with features from the ResNet-18
encoder to produce one defect probability per pixel.

## Set up the environment

The project was developed with Python 3.12 on Windows and an NVIDIA RTX 5070 Ti. Training requires
CUDA; evaluation can run on a CPU, although it will be slower.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install torch==2.14.0+cu130 torchvision==0.29.0+cu130 `
  --index-url https://download.pytorch.org/whl/cu130
python -m pip install -e ".[dev]"
```

If your GPU needs a different PyTorch build, install the matching official build first and then
install this project. All remaining dependencies stay inside `.venv`.

On Linux or macOS, the equivalent environment setup is:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
# Install the PyTorch build appropriate for your platform, then:
python -m pip install -e ".[dev]"
```

### Troubleshooting setup

- If PowerShell blocks activation, run `Set-ExecutionPolicy -Scope Process Bypass` in the current terminal and activate the environment again.
- If CUDA is unavailable, use the CPU-compatible PyTorch build for evaluation; training is expected to be much slower.
- If a command cannot find `fabric_inspection`, run it from the repository root after `python -m pip install -e "."`.

## Reproduce the experiments

Run these commands from the repository root after preparing the environment.

Download and prepare the official AITEX data:

```powershell
python scripts/prepare_dataset.py --download
```

Run the original study:

```powershell
python scripts/run_baseline.py --config configs/baseline.yaml
python scripts/train.py --config configs/unet.yaml
python scripts/evaluate.py --config configs/evaluation.yaml --select-thresholds
python scripts/evaluate.py --config configs/evaluation.yaml --evaluate-test
python scripts/analyze.py --config configs/analysis.yaml
```

Materialise the locked enhanced split and reproduce the matched models:

```powershell
python scripts/prepare_enhanced_protocol.py
python scripts/train.py --config configs/unet_reference_v2.yaml
python scripts/train.py --config configs/unet_enhanced_v2.yaml
python scripts/evaluate.py --config configs/evaluation_reference_v2.yaml --select-thresholds
python scripts/evaluate.py --config configs/evaluation_enhanced_v2.yaml --select-thresholds
```

The final-holdout commands are intentionally not part of the routine workflow. Its results are
already committed, and repeatedly using that split for model decisions would turn it into another
development set.

Run the checks with:

```powershell
python -m pytest
ruff check src tests scripts
python -m pip check
```

## Project layout

```text
configs/                 Experiment and evaluation settings
data/README.md           Dataset source and preparation notes
docs/                    Audit, experiment, and result reports
results/                 Versioned metrics and figures
scripts/                 Command-line entry points
src/fabric_inspection/   Data, model, training, inference, and evaluation code
tests/                   Focused unit tests for the pipeline
```

## From model to line

`src/fabric_inspection/line/` connects the frozen enhanced model to a simulated production
line: a fabric web on a conveyor, a line-scan camera, an inspection station that runs like a PLC
task, and a reject actuator (a marker or diverter) further down the belt.

```mermaid
flowchart LR
    W[Fabric web<br/>belt speed v] --> C[Line-scan camera<br/>256 lines = 1 frame]
    C -- frame complete --> Q[Frame queue]
    Q --> M[U-Net + tiling<br/>largest defect component]
    M -- score --> P{score ≥ threshold?}
    P -- yes --> A[Reject actuator<br/>600 mm downstream]
    P -- no --> PASS[Pass]
    WD[Deadline watchdog] -. late decision .-> F[FAULT: fail-safe reject<br/>+ line stop]
```

**Station states.** Every 2 ms scan the station reads frame-complete signals and inference
results, then sets its outputs. The state is `FAULT` if a fault is latched, else `REJECT` while
the actuator output is on, else `INSPECT` while a frame is queued or being inferred, else `IDLE`.

**Delay compensation.** A rejected frame reaches the actuator `d / v` seconds after it leaves the
camera (`d` = 600 mm). The on command is sent one actuator response time (10 ms) earlier and is
rounded down to a scan; the off command is rounded up. Tests check that the marked web always
covers the whole frame and overshoots by at most one scan of travel on each side.

**Deadlines.** A frame's decision must be ready by the scan that would switch the actuator on for
it. If it is not, the frame is rejected fail-safe (it was never inspected), the station latches
`FAULT` and raises its line-stop output until an operator reset.

### Timing budget

The model has to keep up with the belt. Inference time per full 4096 x 256 frame (189 tiles of
128 px with 64 px overlap, network input 256 px, fp16 on GPU) was measured with
`scripts/benchmark_line_latency.py`, including the threshold and connected-component step:

| Device | Frame p50 | Frame max | Per tile | Max sustained belt speed |
| --- | ---: | ---: | ---: | ---: |
| RTX 5070 Ti | 150.4 ms | 157.0 ms | 0.80 ms | 24.5 m/min |
| CPU (same PC) | 4224 ms | 4290 ms | 22.3 ms | 0.9 m/min |

The speed limit is frame length over the worst measured frame time. With an assumed 0.25 mm of
web per scan line, one frame is 64 mm long. The simulation replays the 38-image final holdout ten
times (380 frames) at each belt speed:

| Belt speed (GPU) | Frame period | Inspected | Missed deadlines | Missed defects | False rejects |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 20 m/min | 192 ms | 380 | 0 | 50 | 50 |
| 24 m/min | 160 ms | 380 | 0 | 50 | 50 |
| 26 m/min | 148 ms | 259 | 121 | 32 | 101 |
| 30 m/min | 128 ms | 39 | 341 | 5 | 202 |

Up to 24 m/min the line makes exactly the offline decisions (5 missed defects and 5 false rejects
per pass, as in the final-holdout table). At 26 m/min the frame queue grows until frames miss
their deadline; fail-safe rejects then hide misses but scrap good fabric. The model's scores are
replayed from `results/evaluation/enhanced_v2_seed42/final_test_per_image.csv`, because the
checkpoint and images are not in Git; the measured latencies come from the same architecture and
tiling, which do not depend on the trained weights.

### Choosing the operating point

The reject threshold trades missed defects against false rejects. Its expected cost per frame is
`c_miss · p · miss_rate + c_false · (1 − p) · false_reject_rate`, where `p` is the defect rate on
the line. Thresholds are chosen on the validation split and then applied to the holdout:

| Miss cost (× false reject) | Defect rate p | Validation miss / false reject | Holdout misses | Holdout false rejects |
| ---: | ---: | --- | ---: | ---: |
| 1 | 0.43 (split) | 0.19 / 0.14 | 5 / 16 | 5 / 22 |
| 20 | 0.43 (split) | 0.00 / 1.00 | 0 / 16 | 22 / 22 |
| 1 | 0.05 | 0.81 / 0.00 | 10 / 16 | 0 / 22 |
| 5 and 20 | 0.05 | 0.19 / 0.14 | 5 / 16 | 5 / 22 |

The frozen threshold from the evaluation is the cost-optimal choice for most settings. At the
extremes, the 37-image validation split cannot separate the classes well enough, so the optimum
collapses to "reject everything" or "reject almost nothing". A production threshold needs far more
validation frames from the target line, at its real defect rate.

### What a PLC handshake would look like

On a real line the station would exchange these signals with the line PLC: inputs for
encoder position (instead of time), frame trigger, line running and fault reset; outputs for
reject, line stop, station ready and a heartbeat bit that toggles every scan so the PLC can detect
a hung inspection PC. Rejections would be tracked by encoder counts in a shift register, so belt
speed changes do not shift the mark.

### Limits

This is a simulation. There is no PLC, no real camera, no encoder and no actuator hardware. The
pixel pitch and actuator distance are assumptions in `configs/line.yaml`, and the latency was
measured on one development PC. Reproduce with:

```powershell
python scripts/benchmark_line_latency.py
python scripts/simulate_line.py --config configs/line.yaml
```

Results are in [`results/line/`](results/line/).

## Is it ready for a factory line?

Not yet. On the clean final holdout, the model still misses 5 of 16 defective images and produces
5 false alarms among 22 normal images. AITEX is also too small and controlled to represent new
looms, cameras, lighting, fabric lots, line speeds, and defect policies.

Next, collect images from the intended production setup, keep fabric lots separate during
evaluation, label more small defects, and choose an operating threshold based on the real cost of missed
defects and false stops (see [From model to line](#from-model-to-line) for the method and the
measured timing budget). In its current
form, the system is best viewed as a strong research or portfolio project and a promising
human-in-the-loop inspection aid.

## Reports

- [Dataset audit](docs/dataset_audit.md)
- [Classical baseline](docs/baseline_results.md)
- [U-Net training](docs/training_results.md)
- [Initial held-out evaluation](docs/evaluation_results.md)
- [Error and robustness analysis](docs/error_robustness_analysis.md)
- [Enhanced validation results](docs/enhanced_validation_results.md)
- [Enhanced final results](docs/enhanced_final_results.md)
- [Inline reject-station simulation](results/line/simulation.json)

For the recommended reading order, start with the dataset audit, then review
the evaluation protocol and final results. The [contributor guide](CONTRIBUTING.md)
covers the checks and repository boundaries for follow-up maintenance.

This is independent work inspired by a real-world textile-inspection brief. It was not
commissioned by, or produced for, the original client.
