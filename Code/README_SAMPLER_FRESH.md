# Balanced small-object crops from original pretrained initialization

Branch `feat/hrcd-hraf-sampler-pretrained`; separate worktree and sealed runtime.

## Future default, updated 2026-10-21

New recipes use `mosaic=1.0`, `mixup=0.4`, **`close_mosaic=0`**: keep Mosaic
and MixUp active through the final epoch. This follows the user's preference
to retain Mosaic during the last ten epochs. The existing implementation closes
both augmentations together, so this default retains both. New submit metadata
records the actual recipe and this additional difference from historical control A.

Job **109778** and its sealed runtime retain `close_mosaic=10`, as originally
submitted. The historical recipe below describes that run; working defaults
apply to future preparations. The metrics viewer reads the saved run recipe
to distinguish actual submitted settings from future defaults.

## Historical job 109778

This is a fresh 75-epoch detector run, not a continuation of the 67.763% detector.
Original three-scale initialization-only checkpoint:
`/home/buiminhquan/CausalUAV/.worktrees/hrcd-hraf/Code/yolov8x-hrcd1-init.pt`,
SHA256 `53a00dd352d8bf1242d46e62b290655704963070a62a5cbc39e2c07cc0c478cf`.
Verified runtime is copied from the completed control-A snapshot
`hraf_train_sweep_20261018_155235`, without changing its original source.

Keep the four-scale YOLOv8x-World HRAF/P2 detector, original MCR causal reasoning,
CLIP class/context initialization and causal-memory behavior, WIoU/DFL, optimizer
and precision. No contrastive/quality/prompt/resnet module is introduced. All
backbone parameters normally trained by the original recipe remain trainable;
the fixed DFL integral projection remains fixed as usual. Preflight explicitly
requires finite nonzero gradients in the first backbone convolution.

Matched recipe: 75 epochs, 1536, global batch8 over two A10080 GPUs, AdamW lr=.001,
linear lrf=.01, warmup3/bias .1, nbs64, weight decay .0005, seed0. Original
mosaic1/mixup.4, scale.5/translate.1 and HSV/flips remain. Mosaic/mixup close in
the final10 epochs. BF16 convolution, FP32 loss geometry and full-image AP.

Sampling is enabled from epoch1 through75: each source-image fetch has 50%
probability of using a native768/1024 crop. Eligible targets have short side
below16 pixels after full-image max-side1536 scaling. Crop selection targets an
eligible object with 75% probability, using capped sqrt(max TRAIN class count /
class count) weights; remaining/fallback crops are uniform. Keep the target's
context when it fits and all intersecting GT, clipped/normalized to the crop.
Resize the cropped patch to max-side1536 before Mosaic, matching normal source
image loading. Preserve Mosaic's rolling image-index buffer even if the first
image is cropped; never put a cropped image into the full-image cache.

Use YOLOMultiModalDataset to retain the original text sampling and label-remapping
logic. Crop selection happens BEFORE text augmentation, using original class IDs.
Tests exercise real crop/Mosaic/MixUp and text/GT alignment, including closing
Mosaic. With Mosaic/MixUp, 50% applies to source-image fetches, not an exact
50/50 composition of final augmented canvases. No crop curriculum is used.

Weights are computed from all6471 pinned TRAIN label files (343205 raw rows;
standard YOLO loader removes four duplicate rows to343201). Labels are hashed
against the original TRAIN manifest. VAL/TEST labels do not determine sampling.
The reference is controlA/job109242: full AP50=67.746%, AP75=52.292%, AP=47.262%.
Published69.441% uses a different, later crop-finetuned detector and remains the
final pipeline target. Compared with controlA, the new intervention includes
both crop exposure and balanced small-object target selection; it is not a pure
class-weighting ablation.

Per-epoch checkpoint fitness is .5*FULL AP50+.5*FULL AP50:95, FP32/conf.20/NMS.50,
548VAL images. Save best_map50.pt separately. After training, export TRAIN+VAL
full/crop768 predictions and refit the two calibrators on TRAIN using the same
original fit/tune split and fixed fusion policy. No policy search, no TEST read.
VAL remains a development set. No gain is claimed until the run completes.

## Completed results

Job 109778 completed all75 epochs. On the local Ultralytics evaluator, the
frozen epoch69 detector scored full-image AP50/AP75/AP50:95 of
67.896/52.642/47.627. Full-image plus crop768 scored 69.366/53.839/48.490;
the fixed TRAIN-fitted uncertainty and voting pipeline scored
69.954/54.308/48.881. These are validation results, not test results.

The same cached predictions were also exported without score or box changes
and evaluated by the pinned stock VisDrone toolkit. Its weighted AP50/AP75/AP
were 66.568/45.820/42.654. The toolkit's equal-class macro values were
64.246/46.203/42.363. Keep the local and official protocols distinct; the
lower toolkit AP50 means the local 69.954 must not be presented as an official
VisDrone score. Details and the pinned evaluator are in
`Code/releases/sampler_pretrained_69954.json` and `Code/run_official_visdrone.m`.

Resources: convergence, 2 A10080 GPUs,16CPUs,96GB hostRAM,24h maximum. The submitter
checks the user's five-active-job-ID cap under a shared submission lock. Optional
`wait-submit` polls every30s without allocating a Slurm job or GPU and submits
only after a slot is free; it does not cancel any existing run. Normal submission
is used when a slot is already available.

```bash
cd ~/CausalUAV/.worktrees/hrcd-hraf-sampler-pretrained/Code
python submit_sampler_fresh.py prepare
python submit_sampler_fresh.py submit
python show_sampler_metrics.py --all
```

Metadata records unique log paths that can be tailed before training starts.
GPU preflight checks three full/crop backward steps, original pretrained
transfer, early backbone gradients, WIoU updates, FP32 validation immutability,
save/reload and actual saved-checkpoint full/crop raw-logit parity. Two-rank
WIoU checks precede the preflight. No sealed snapshot is edited after submission.
