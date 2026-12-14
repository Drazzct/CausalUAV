#!/bin/bash -l
#SBATCH --job-name=HRAF69_Pipeline
#SBATCH --partition=convergence
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=02:00:00
set -euo pipefail
CODE=/home/buiminhquan/CausalUAV/.worktrees/hrcd-hraf-train-uncertainty/Code
export SNAPSHOT_DIR="${CODE}/experiments/${1:?Snapshot name}"
shift
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd "$SNAPSHOT_DIR"
source /home/buiminhquan/miniconda3/etc/profile.d/conda.sh
conda activate causaluav
export PYTHONPATH="$SNAPSHOT_DIR" PYTHONDONTWRITEBYTECODE=1
export MPLCONFIGDIR="$SNAPSHOT_DIR/.matplotlib" YOLO_CONFIG_DIR="$SNAPSHOT_DIR/.ultralytics_config"
mkdir -p "$MPLCONFIGDIR" "$YOLO_CONFIG_DIR"
sha256sum --check --quiet adapter.sha256
python -m unittest test_pipeline69 test_pipeline69_diagnostics test_class_reassignment test_pre_nms_logits test_uncertainty_features test_uncertainty_variants test_uncertainty_sweep test_uncertainty_consensus test_train_rerank_selection -q
python -u pipeline69.py run --config "$SNAPSHOT_DIR/pipeline69_config.json" --output "$CODE/runs/pipeline69_${SLURM_JOB_ID}" "$@"
