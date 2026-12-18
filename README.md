# MuSE-LAMP

MuSE-LAMP provides image analysis code for four-channel, label-free digital LAMP experiments. It processes bright-field videos to identify droplets, classify their amplification status, and estimate target concentrations for each channel.

## Overview

The analysis pipeline combines:

- **YOLOv11 instance segmentation** to detect droplets and measure their projected areas.
- **BoT-SORT tracking** to associate droplets across frames and combine repeated observations.
- **ConvNeXt V2 classification** to distinguish positive and negative droplets.
- **Droplet volume correction and Poisson estimation** to calculate concentrations independently for each channel.

Target identity is assigned through the experimental channel layout, while the classifier determines droplet positivity.

## Main Files

| File | Purpose |
| --- | --- |
| `4C_workCode.py` | Main video analysis and quantification pipeline |
| `4C_workCode_debug.py` | Random-frame inspection and debugging |
| `botsort_reid.yaml` | Tracking configuration |
| `train_ConvNeXtV2-B_cls.py` | Binary classification model training |
| `train_seg_yolo.py`, `train_yolov11.py` | Segmentation dataset conversion and model training |
| `units/quantification.py` | Droplet volume and concentration calculations |

## Usage

Model weights and the example video are stored using [Git LFS](https://git-lfs.com/). After installing Git LFS and cloning this repository, download them with:

```bash
git lfs install
git lfs pull
```

The code uses Python with PyTorch, Ultralytics, timm, OpenCV, and supporting scientific computing libraries. After setting up the dependencies and downloading the LFS files, run the included example from the repository root:

```bash
python 4C_workCode.py
```

Results include droplet tracking records and per-channel concentration summaries.

### Droplet size and concentration

Use the original video's pixel calibration in µm/px. The main pipeline uses
1.72 µm/px by default and the four-channel reviewer videos use 1.472 µm/px.
Resized contours are mapped back to source pixels. The main, LOD and agreement
pipelines average five accepted areas per track. The size-distribution analysis
uses the median accepted area in the assigned channel.

For representative area `A` in px² and scale `s`, the projected diameter
is `d = 2s√(A/π)` in µm. Volume is `πD³/6 × 10⁻⁹` µL, using the
equivalent sphere diameter `D` defined in [quantification.py](units/quantification.py).

| Projected diameter | Volume estimate | Eligible for concentration |
| --- | --- | --- |
| 0 < d < 48.7 µm | D = d | Yes |
| 48.7 ≤ d ≤ 238.2 µm | Calibrated cubic | Yes |
| d > 238.2 µm | Same cubic, extrapolated | No |

The threshold applies to each droplet after combining frames. Tracking results
retain `projected_diameter_um`, `volume_ul` and `is_extrapolated`. The
concentration summary keeps `N_total`, positive and negative counts, positive
rate, `avg_radius_eq(um)` and `volume_for_concentration(uL)` restricted to
eligible droplets. `N_all` and `volume_all(uL)` include extrapolations.
`N_extrapolated` and `volume_extrapolated(uL)` report that subset separately.
Concentration stays blank for channels with no eligible droplets or only
eligible positives. The extrapolated volumes are outside the calibrated range.

Old segmentation caches may already exclude large droplets. Reprocessing the
source video is necessary to recover observations missing from those caches.

The default configuration uses `Sample/SAMPLE.mp4` and the included trained weights. For your own experiments, update the video paths and experiment-specific parameters in `4C_workCode.py`.

Only three local weight files referenced by the code are included:

| Weight | Purpose |
| --- | --- |
| `runs/segment/seg_runs/droplet_seg_v2/weights/best.pt` | Trained droplet segmentation model |
| `convnextv2b_cls_runs/ConvNeXtV2-B/best.pt` | Trained positive/negative droplet classifier |
| `yolo11n-seg.pt` | Pretrained initialization for segmentation training |

Classification training obtains its pretrained backbone through timm. Final-epoch checkpoints and unused legacy weights are excluded.

One example video is provided in `Sample/` for testing. Other experimental videos, datasets, standalone plotting scripts, and generated results are not included.
