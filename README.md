# CoZoom: Causal Context Meets Cross-View Zoom for Small-Object Detection in UAV Imagery

Code, evaluation records and manuscript sources for CoZoom. The reference model
is native GELAN-E with semantic causal context refinement (SCCR),
Semantic-Detail Reconstruction Fusion (SDRF/P2), object-aware crop sampling
(OACS) and cross-view uncertainty refinement (CVUR).

## Results

VisDrone validation, 548 images, all ten classes:

| Inference stage | AP50 | AP75 | AP50:95 |
|---|---:|---:|---:|
| Full image | 69.696708 | 55.223728 | 49.294232 |
| Full + crop768 | 70.609127 | 55.303676 | 49.687652 |
| Full + crop768 + TRAIN-fitted CVUR | **71.249141** | **56.179452** | **50.188913** |

Local Ultralytics metrics, FP32, confidence 0.20, NMS IoU 0.50. They are not
official VisDrone-toolkit AP. VAL selected the detector checkpoint and guided
method development; calibrators are fitted on TRAIN only. One detector seed is
reported, and no independent VisDrone TEST result or end-to-end latency is
claimed.

UAVDT official TEST serves as VAL, so it is not an independent test.
HRSC2016-HBB uses its held-out TEST with local horizontal-box AP, which is not
comparable with published oriented-box AP.

## Repository layout

| Path | Contents |
|---|---|
| [`Code/`](Code/) | Model, training, calibration, evaluation and their tests |
| [`Code/reports/gelane_110716/`](Code/reports/gelane_110716/) | Reference-run reports and 75-epoch history |
| [`THIRD_PARTY.md`](THIRD_PARTY.md) | Upstream code, papers and licenses |

## Installation

Python 3.10 on Linux. CUDA 12.1 is the reference environment.

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

Use the bundled `Code/ultralytics` fork, not the pip `ultralytics` package.

## Inference with the trained model

Download `cozoom-gelane-71.249.zip` from the
[Release](https://github.com/waanney/CausalUAV/releases/tag/cozoom-gelane-71.249)
(SHA256 `86d39d01b46c0d0465c97f7ff8805d2fc028cf6db5aede4a6994dac417a7050c`).
It contains the detector, both calibrators, the exact runtime and checksums.

```bash
python predict.py --source /path/to/image.jpg --device 0 --output predictions
python validate.py --data /path/to/VisDrone.yaml --device 0 --batch 8 --output validation
```

Passing only the detector checkpoint to generic YOLO skips the crop,
calibration and voting stages, so it does not reproduce 71.249% AP50.

## Training

Recipe: 75 epochs, `imgsz=1536`, global batch 8 with `nbs=64`, AdamW 0.001,
seed 0, `mosaic=1.0`, `mixup=0.4`, `close_mosaic=0`, generic pretrained
initialization. Detector and CVUR are trained sequentially, not end to end.

- [Architecture, recipe and launch commands](Code/README_GELAN.md)
- [Model graph](Code/ultralytics/cfg/models/v8/yolov8x-worldv2-gelan-e-hraf-p2.yaml)
- [Detector training and preflight](Code/train_sampler_fresh.py)
- [Export, TRAIN calibration and fixed-policy evaluation](Code/finish_recipe_sweep.py)

Launchers contain the original cluster paths and queue integration. Datasets
and pretrained weights are not included; configure both for your server. The
Release entry points are the portable route.

## Tests

```bash
cd Code
PYTHONPATH=. python -B -m unittest test_gelan test_sampler_fresh test_recipe_sweep -q
PYTHONPATH=. python -B -m unittest discover -s tests -p test_hraf.py -q
```

## License

[AGPL-3.0](LICENSE), inherited from the bundled Ultralytics code. Vendored
YOLOv9 keeps its GPL-3.0 license. See [`THIRD_PARTY.md`](THIRD_PARTY.md).
