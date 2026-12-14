# HRCD + HRAF experiment

Branch: `feat/hrcd-hraf`; worktree: `.worktrees/hrcd-hraf`.

This adapts HRAF from DFA-Det (https://doi.org/10.3390/pr14152409), equations
20–28. It is our implementation from the paper, not the authors' code or a
reproduction of the full DFA-Det detector.

Only the added P2 path changes. Layer 22 takes causal P3 (layer 15) and backbone
P2 (layer 2), projects them to 160 channels at the x scale, performs learned
3x3 feature-aggregated upsampling, sigmoid semantic refinement and global/local
adaptive fusion. Layer 23 is an identity retaining the semantic layer numbering.
Layer 24 C2f produces the same 320-channel P2 predictor input as HRCD-1.
Layers 0–21 and P3/P4/P5 detection branches retain their original architecture.
LGRE, the CLIP confounder dictionary and causal FeatureInteraction remain active.
PKI, AFPL, AFSL and the DFA-Det loss are not added.

The upsampler aggregates coarse neighborhoods before pixel shuffle, avoiding a
9-neighbor tensor on the full P2 grid. Tests compare it against an explicit
high-resolution reference and verify gradients and original predictor equality.

Both runs use the exact same native MCR initialization checkpoint as HRCD-1,
YOLOv8x, image size 1536, 75 epochs, seed 0, AdamW, two A100 80GB GPUs, AMP and
checkpoint fitness `0.5*mAP50 + 0.5*mAP50-95`. Global training batches are 4 and 8
(2 and 4 per GPU). Per-epoch validation retains the baseline config (`conf=0.21`,
NMS IoU 0.55) for CSV comparison. Separate final best-checkpoint validation uses
`conf=0.001`, NMS IoU 0.50, batch 8 and FP32, matching the latest HRCD-1 diagnostic.
Do not compare these two validation protocols as if they were identical.

Training requires a passing GPU preflight for the exact source manifest and
initialization checkpoint. Preflight checks transfer, unchanged original
predictions, real losses and HRAF gradients, EMA and saved-checkpoint validation.
Training and standalone validation use sealed source snapshots.

```bash
cd ~/CausalUAV/.worktrees/hrcd-hraf/Code
python show_metrics.py x4
python show_metrics.py x8
```

Prepare (after committing reviewed source), submit and inspect preflight:

```bash
python prepare_hrcd1_experiment.py --name hrcd_hraf_x1536_b4_20261010 --profile hraf_x1536_b4_2gpu
python prepare_hrcd1_experiment.py --name hrcd_hraf_x1536_b8_20261010 --profile hraf_x1536_b8_2gpu
python submit_hrcd1.py preflight --name hrcd_hraf_x1536_b4_20261010
python submit_hrcd1.py preflight --name hrcd_hraf_x1536_b8_20261010
python submit_hrcd1.py train --name hrcd_hraf_x1536_b4_20261010 --preflight-job JOB_ID
python submit_hrcd1.py train --name hrcd_hraf_x1536_b8_20261010 --preflight-job JOB_ID
```
