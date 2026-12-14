# Unified HRAF 69.441 training, calibration and inference workflow

One entry point: `pipeline69.py`. One editable configuration: `pipeline69_config.json`. The initial reference was AP50 **69.2166838575%**, AP75 **52.7970561640%**, AP50-95 **47.9792105990%** on VisDrone validation.

**Completed and adopted:** job 109238 reached AP50 **69.4409610543%**, AP75 **53.0259931089%**, AP50-95 **48.0961642909%** with voting strength 0.80 and matching IoU 0.60. Its starting reference was job 109237: AP50 **69.4297477747%**, AP75 **52.9111833139%**, AP50-95 **48.0739020538%**, which raised the final fusion cap from 300 to 1000. The latest gain is small: +0.011213pp AP50, +0.114810pp AP75, +0.022262pp AP50-95. The working config uses this latest winner, with stable calibration artifacts and timestamped backups. Results: `reports/pipeline69_20261018/README.md`.

The detector is HRAF YOLOv8x-World with P2/P3/P4/P5 and the inherited causal/text path. Its historical training was the 75-epoch HRAF run followed by object-aware full/crop fine-tuning (25-epoch budget, selected checkpoint at fine-tuning epoch 8). This workflow accepts that trained detector checkpoint. As requested for the first parameter round, it reuses the detector, logits cache and trained calibrators. Detector training is a separate upstream stage; calibration is learned after detector training and is not joint backpropagation through the detector.

```mermaid
flowchart LR
    A[Trained HRAF detector] --> B[Full image 1536 + native crop768]
    B --> C[Candidate boxes + 10 raw class logits]
    C --> D[TRAIN fit: foreground / quality + class calibration]
    D --> E[TRAIN tune: choose fusion parameters]
    E --> F[VAL: AP50 / AP75 / AP50-95]
    F --> G[Best inference bundle + stop on gain]
```

## The actual method

1. Run the frozen detector on full images and native 768-pixel crops resized to 1536. Preserve ten exact pre-sigmoid class logits per surviving candidate. Full/crop NMS and crop-edge handling remain the measured implementation.
2. Compute the original 46 prediction-only features and train-selected full/crop uncertainty rerank. Baseline recipe: cluster IoU 0.85, entropy gate 0.5, penalty 0.5, full/crop prior 1.5/1.0.
3. Learn the 46 -> 64 -> 32 foreground/conditional-class/quality network on non-ignore TRAIN proposals. Foreground uses BCE, conditional class CE on positives, and quality uses 0.5*SmoothL1 to same-class IoU. The original network's foreground and quality outputs are used here.
4. Learn the 56 -> 64 -> 32 -> 10 conditional-class network using the 46 features plus ten raw logits. Use correct-location non-ignore TRAIN proposals and CE to nearest-GT class. Proposal class labels stay unchanged; the model adjusts class confidence.
5. Initial scoring was `s_fg = s_rerank^0.75 * P(foreground)^0.25`. The adopted scoring is now `s_fg = s_rerank^0.35 * P(foreground)^0.65`, followed by `s_final = s_fg^0.75 * P(class|foreground)^0.25`.
6. Select at most one full and one crop representative of the same class, IoU >=**0.60**, weighting coordinates by `s_final * quality / (1-quality+0.05)` and interpolating with strength **0.80**. Job 109238 changed these from 0.70 / 0.50. Fixed final conf=0.20, NMS IoU=0.50. Final fusion max_det is **1000** (previously 300); per-view export remains capped at 300. These cap/voting settings are part of the reported inference protocol.

All stages use the same source-checkpoint SHA256. The config pins cache manifests, cache bytes and both model hashes. A calibrator from a different detector is rejected.

## Current parameter search

The complete ordered search is declared before new validation results:

The completed job 109238 started from job 109237's adopted foreground=0.65, class=0.25, voting=0.50, matching IoU=0.70, NMS IoU=0.50, max_det=1000. Its ordered rounds were:

1. Final NMS IoU: 0.40, 0.45, 0.55 or 0.60.
2. Voting strength: 0.25, 0.35, 0.65 or 0.80.
3. Voting matching IoU: 0.60, 0.65, 0.75 or 0.80.
4. Conditional-class blend: 0.10, 0.15, 0.20, 0.30 or 0.35.

The prior job 109237 compared foreground exponents 0.70/0.75/0.80/0.90, retained 0.65 on TRAIN tune, then selected final cap 1000 over 300/500. Earlier job 109222 selected foreground 0.65 over 0.25/0.35/0.45/0.55. Those submitted configs remain unchanged.

The next authorized experiment, **job 109239**, starts from job 109238's adopted 69.4409610543% recipe. It runs only the previously unreached class-blend comparison: **0.10 / 0.15 / 0.20 / 0.30 / 0.35**, with identity-to-reference 0.25 included as the incumbent. The detector, both fitted calibrators, foreground exponent 0.65, voting 0.80, pairing IoU 0.60, final NMS 0.50 and max_det=1000 remain fixed. `diagnostics.enabled=true` adds error analysis after the search; no detector or calibration gradients are used.

Train selected class exponent **0.35**, but its locked validation result was AP50 **69.4054758110%**, AP75 **52.9343364440%**, AP50-95 **48.0477989111%**. This loses **0.035485pp AP50** versus the incumbent, so job 109239's best bundle preserves class exponent **0.25** and the previous 69.4409610543% AP50. Only the train-selected candidate was evaluated on VAL; these are not five separate validation trials. Error analysis uses the preserved winner.

**Job 109240** tests controlled class reassignment using the same frozen detector/calibrators and 69.4409610543% reference. Five predeclared gate presets combine foreground, conditional-class confidence/margin, raw-logit support and optional cross-view agreement. Reassignment runs after base coordinate voting and preserves XYXY; a final class-aware NMS removes new duplicates. Exact anchor provenance is maintained through both base NMS passes. The selected nonidentity TRAIN preset is audited/locked before a paired VAL evaluation, even if it loses to identity on TRAIN. The unchanged reference remains a deployment fallback. See `README_CLASS_REASSIGNMENT.md`; `reassignment=None` is the exact legacy inference path. The suite is now 53 tests. General error diagnosis is disabled for this run; specific TRAIN/VAL reassignment audits remain automatic.

**Completed: reassignment rejected.** Job 109240 selected the cross-view gate on TRAIN, but VAL AP50 fell to **69.3454939040%**, AP75 **53.0125111097%**, AP50-95 **48.0913756723%**. It proposed 1,188 switches on VAL, with zero switched detections retained and **265 fewer TP50**. The method mainly suppressed boxes rather than recovering missing classes. The working reference remains **69.4409610543%**, with reassignment disabled. Audits and the rejected preset remain available for review; no detector/calibrator weights changed.

Each round starts from the best validation incumbent, includes its train score, evaluates candidates on the same 2,098 held-out TRAIN image groups, and chooses maximum train AP50 (tie-break 0.5*AP50+0.5*AP50-95). It writes a candidate/model/config lock before a separate validation process reads VAL predictions. A candidate that loses on validation does not become the next round's center. Validation therefore controls search centers as well as stopping/promotion.

Stop at the first validation AP50 improvement of at least **0.01 percentage points** versus the measured starting reference, or after the four declared rounds. Job 109238 retained NMS 0.50, then selected voting 0.80 (val AP50 69.43101267397%, AP75 53.0001849795%, AP50-95 48.1002140627%). That AP50 gain was below the stopping threshold. Round 3 selected matching IoU 0.60 and reached AP50 69.4409610543%, exceeding the 69.4397477747% threshold, so the class-blend round was not run. The voting-only round's AP50-95 is slightly higher than the final winner; selection follows AP50. After adoption, a future experiment's gain threshold is **69.4509610543%**; update the declared candidates before submitting again. Keep the best measured recipe and models even when a later candidate fails. Exhausting the search is not a claim of improvement. Per-view export stays at conf=0.20/NMS=0.50/max_det=300. Final conf stays 0.20; final max_det remains 1000. The same AP evaluator processes all predictions without imposing another 300-box cap.

The first declared search, job 109221, tested larger class blending, separate geometry and foreground/voting. Its train-selected validation candidates reached AP50 69.131%, 69.152% and 69.202%; none beat the 69.217% incumbent. Its complete unchanged reference bundle remains under `runs/pipeline69_109221/`. Job 109222 improved the foreground blend; job 109237 improved the final detection cap; job 109238 improved the voting settings. The current bundle is `runs/pipeline69_109238/best_bundle.json`.

Calibration gradients and normalization use TRAIN fit groups (4,373 images); model epochs use held-out TRAIN loss; inference candidates use TRAIN-tune AP. **Validation controls search stopping and final promotion**, as requested for iterative parameter development. That feedback is recorded explicitly; these are development-set scores, not independent-test estimates. No test data enters this search.

## Commands

For the published winner, use `pipeline69_best_69441.json`. It fixes the
69.4409610543% policy and evaluates an identity-only declared round; no new
parameter exploration or calibration fitting is requested:

```bash
cd ~/CausalUAV/.worktrees/hrcd-hraf-train-uncertainty/Code
python pipeline69.py submit --config pipeline69_best_69441.json
```

The config retains the measured Convergence paths and hashes; the Slurm runner
also targets this worktree. Moving to another machine/check-out requires setting
the corresponding detector/cache/dataset/runner paths. A fresh Git clone alone
does not contain the trained detector or multi-image prediction caches. Two
small calibrators are included, with matching SHA256 in
`releases/pipeline69_69441.json`; the complete detector checkpoint is referenced
by SHA256 `de878db0409427fd52ec56e51faa930ec9505370240b2c243562bd5b89eb7519`.

`pipeline69_config.json` is the historical development configuration (including
the rejected reassignment trial); the explicit published config above avoids
rerunning that negative experiment. Its inference reference also keeps
reassignment disabled. Historical archives are unchanged, including negative
results. No running jobs or submitted source snapshots were edited for this
publication.

Run parameter search using the current measured detector/cache/models:

```bash
python ~/CausalUAV/.worktrees/hrcd-hraf-train-uncertainty/Code/pipeline69.py submit
```

Edit only `pipeline69_config.json` for the next experiment. Submit creates a new checksum-protected runtime; it never edits a submitted snapshot. Every trial records all parameters and AP metrics. The Slurm partition is `convergence`; this first search is CPU-only.

Put candidate changes in `search.rounds[].changes`. `reference_policy` and `expected_reference` describe the measured incumbent and should move together. After a completed gain, adopt the winning bundle to advance the next experiment's baseline, preserving a timestamped config backup:

```bash
python ~/CausalUAV/.worktrees/hrcd-hraf-train-uncertainty/Code/pipeline69.py adopt --bundle /absolute/path/to/run/best_bundle.json
```

Adoption verifies model/checkpoint hashes, keeps stable copies of the small calibrators under `artifacts/pipeline69/`, rejects a worse AP50 incumbent or a changed detector, and never edits a submitted runtime config.

Refit both calibration networks in the same flow, then search:

```bash
python ~/CausalUAV/.worktrees/hrcd-hraf-train-uncertainty/Code/pipeline69.py submit --refit
```

Their epochs, batch size, LR, decay and seed are in `calibration`. Defaults reproduce the prior 12-epoch AdamW protocol: batch 4096, lr0 0.001, final LR 0.1x, weight decay 0.0001, seed 2026. A refit writes new artifacts and preserves the old models/reference as a fallback. It does not alter detector weights.

If changing the detector checkpoint or crop export, update the detector path/hash and invalidate its old calibrators. Export new train/val logits and fit new calibrators:

```bash
python ~/CausalUAV/.worktrees/hrcd-hraf-train-uncertainty/Code/pipeline69.py submit --refresh-cache --refit
```

This mode requests one A100 80GB GPU. When switching to a genuinely new detector, remove the old `expected_reference` entry; old model paths are unused by `--refit`, and fresh calibration belongs to the new detector SHA. The existing upstream detector training runner supplies the new checkpoint; this command exports and calibrates it rather than training a new backbone.

Show progress:

```bash
python ~/CausalUAV/.worktrees/hrcd-hraf-train-uncertainty/Code/show_pipeline69.py
```

## Outputs and deployment

Each job creates `runs/pipeline69_JOB/` containing requested/effective config, optional fit history/models, per-round train selections, checksum locks, validation comparisons, `results.csv`, `summary.json`, and `best_bundle.json`. Small calibrators are copied into `artifacts/`; detector weights stay referenced by path and SHA256.

`Pipeline69.from_bundle(path).predict_candidates(candidates, logits, n_full, shape)` runs the selected inference recipe with no labels or GT. Input arrays must be the aligned full+crop output from the logit exporter. This is also the exact implementation used by train tuning and validation; no separate inference-only formula is maintained.

Tests cover equivalence with the earlier 69.217 recipe, real eight-image cached outputs, geometry independence from class confidence, gain thresholds, parameter bounds and fit-only normalization. The optional full-cache export continues to audit exact NMS payload parity.

## Read-only error diagnosis

`diagnose_pipeline69.py` runs after the completed search when enabled by config. It analyzes the selected bundle and requested reference on TRAIN-tune (2,098 images) and VAL (548 images), reproducing the stored validation AP values within 1e-6. No labels change inference, no parameters are fitted during diagnosis, and only TRAIN-tune errors enter `train_hard_examples.jsonl`. `val_errors_readonly.jsonl` is a separate development diagnostic, never a training input.

The GT categories are exhaustive: correct one-to-one same-class match at IoU>=0.50; remaining same-class match competition; wrong-class nearby box at IoU>=0.50; nearby box with IoU in [0.10,0.50); no nearby box. Matching uses the vendored AP validator's exact convention and IoU implementation. Wrong-class proximity can involve a neighboring object and is not a causal proof of misclassification.

For each unmatched GT, separately record whether the original exported cache lacks any IoU>=0.50 box, has a good same-class candidate not recovered by the final pipeline, or has good candidates only under other classes. These independent coverage counts are not AP or one-to-one oracle recall. They cannot identify which upstream stage discarded an unavailable proposal. Voting can still improve imperfect raw coordinates.

Prediction errors are exclusive: TP, duplicate, classification, localization, combined class/localization, or background. Ignore-overlap FPs (IoA>=0.50) are flagged separately without changing the existing AP protocol. Class reports also include native-area size bins, fixed-threshold recall, per-class AP50 and wrong-class overlap pairs. Such FP pair counts may repeat the same GT.

```bash
python ~/CausalUAV/.worktrees/hrcd-hraf-train-uncertainty/Code/show_pipeline_errors.py
python ~/CausalUAV/.worktrees/hrcd-hraf-train-uncertainty/Code/show_pipeline_errors.py --job 109239 --all
```

Reports are under `runs/pipeline69_JOB/diagnostics/`: protocol, train/val JSON and class CSV, progress, and separate error lists. The viewer defaults to awning-tricycle, bicycle and tricycle. Seven diagnostic tests check errors, duplicates, crowd matching, cache loss, ignores and exact AP matching, bringing the job preflight suite to **45 tests**.
