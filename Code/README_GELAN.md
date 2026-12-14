# GELAN-E backbone experiment on VisDrone

## Completed reference: job110716, epoch63

The main branch contains the training and inference source used by the completed
**71.249% VisDrone validation AP50** pipeline. The source is checked against
the immutable job110716 runtime; its report is in
`reports/gelane_110716/publication.json`. The code commit does not retrain or
change the detector, calibrators, policy, submitted jobs or sealed runtimes.

| Inference stage | Local AP50 | Local AP75 | Local AP50:95 |
|---|---:|---:|---:|
| Full image | 69.696708 | 55.223728 | 49.294232 |
| Full + crop768 | 70.609127 | 55.303676 | 49.687652 |
| Full + crop768 + TRAIN-fitted CVUR | **71.249141** | **56.179452** | **50.188913** |

All548 official VAL images and all ten classes are retained. These are pinned
local Ultralytics FP32/conf0.20 results, not official VisDrone-toolkit scores.
Detector checkpoint selection and prior method development use VAL; only
TRAIN labels fit the calibrators. The result is one detector seed.

**To run the complete trained model on another computer**, download and unzip
the [complete GitHub Release](https://github.com/waanney/CausalUAV/releases/tag/cozoom-gelane-71.249).
It includes the detector, both calibrators, portable prediction/validation
entry points, exact runtime, dependencies and checksums. `detector.pt` alone
does not produce the71.249% complete-pipeline score. Follow the ZIP's
`README.txt`; for example, from the extracted package:

```bash
python predict.py --source /path/to/image.jpg --device 0 --output prediction
python validate.py --data /path/to/VisDrone.yaml --device 0 --batch 8 --output validation
```

ZIP SHA256:
`86d39d01b46c0d0465c97f7ff8805d2fc028cf6db5aede4a6994dac417a7050c`.
Weights are Release assets rather than Git source files.

The training launchers below preserve the original Convergence paths and
require the original datasets, generic pretrained initialization and optional
author-code extraction dependencies. A clone includes the complete code, but
not those external assets or existing server queue state. For relocated
inference, use the Release entry points above. The archived75-epoch CSV and
final stage reports are under `reports/gelane_110716/`.

## Architecture and historical training protocol

The GELAN-E implementation on `main` replaces the YOLOv8x backbone of the
sampler detector with all 29 native backbone nodes from official YOLOv9-E,
including CBLinear/CBFuse routing. Outputs 19/22/25/28 feed four new 1x1
projections (256/512/1024/1024 to 160/320/640/640 channels). The retained
SPPF/PAN, causal C2fAttn, HRAF and WorldDetect consume the same channel widths
and physical strides as before. The final head predicts at P2/P3/P4/P5.

The official generic **COCO-pretrained** YOLOv9-E checkpoint initializes every
native backbone tensor. The original generic World checkpoint initializes
retained SPPF/neck and P3/P4/P5 predictor slots through explicit semantic
mapping. New projections, HRAF, P2 refinement/predictor and previously absent
causal additions retain initialization. Neither source is VisDrone-finetuned.
The official PGI auxiliary detection branches and losses are **not** included:
this experiment tests the pretrained GELAN-E backbone in the current detector,
not the complete YOLOv9 training method. Author code/license/provenance are
retained under `vendor/yolov9`.

Initialization requires exact native state keys/shapes and numerical parity of
all four native feature outputs against the author implementation. The real
1536px full/crop BF16 backward, nonzero early-backbone gradient, DDP WIoU state,
FP32 validation, saved-model reload and raw-logit export are checked inside the
GPU allocation before training. A failed gate aborts; no silent recipe fallback.

Recipe: VisDrone official train/val, 75 epochs, 1536, global batch8 across two
A10080 GPUs, nbs64, AdamW lr0=.001, seed0, original small/rare-object sampler.
Mosaic=1.0 and MixUp=.4 stay enabled through the final epoch (`close_mosaic=0`).
`best.pt` uses .5 FULL AP50 + .5 FULL AP50:95; `best_map50.pt` is saved separately.
After training, the selected detector exports full/crop768 logits, fits its own
calibration on TRAIN only and applies the original fixed fusion/voting policy.
Primary scores use the local Ultralytics evaluator, FP32, conf=.20, NMS IoU=.50;
these are not official MATLAB VisDrone toolkit scores.

Reference: historical sampler109778 pipeline AP50=69.9538236%, with
close_mosaic=10. Control109859 uses the matching continuous augmentation policy
and reached pipeline AP50 approximately69.953%. Compare full-image and final
pipeline stages separately. The completed result is reported above; comparisons
with109778 do not isolate the backbone because augmentation schedules differ.

```bash
cd ~/CausalUAV/.worktrees/hrcd-hraf-gelan-e-backbone/Code
python show_gelan_metrics.py --all
tail -f slurm_logs/gelan.err
```

`submit_gelan.py prepare` seals a new immutable runtime; `queue` registers it in
the shared dispatcher, respecting all running/pending job IDs and the five-job
limit. Full initialization and GPU checks execute in the same allocation as
training. Existing jobs, checkpoints and sealed runtimes are preserved.
