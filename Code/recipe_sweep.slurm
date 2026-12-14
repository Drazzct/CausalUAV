#!/bin/bash -l
#SBATCH --partition=convergence
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --gres=gpu:a100_7g.80gb:2
#SBATCH --time=24:00:00
set -euo pipefail
export SNAPSHOT_DIR="${1:?Sealed runtime}"
PROFILE="${2:?A-E}"
OUTPUT="${3:?Output directory}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$SNAPSHOT_DIR" PYTHONDONTWRITEBYTECODE=1
export YOLO_CONFIG_DIR="$OUTPUT/.ultralytics" MPLCONFIGDIR="$OUTPUT/.matplotlib"
mkdir -p "$YOLO_CONFIG_DIR" "$MPLCONFIGDIR"
cd "$SNAPSHOT_DIR"
module purge
module load gcc/10 cuda/12.1
source /home/buiminhquan/miniconda3/etc/profile.d/conda.sh
conda activate causaluav
sha256sum --check --quiet adapter.sha256
python -m unittest test_recipe_sweep test_pipeline69 test_pipeline69_diagnostics test_class_reassignment test_pre_nms_logits test_uncertainty_features test_uncertainty_sweep test_uncertainty_variants test_uncertainty_consensus test_train_rerank_selection -q
export SWEEP_DDP_REPORT="$OUTPUT/ddp_preflight.json"
python -m torch.distributed.run --standalone --nproc_per_node=2 preflight_sweep_ddp.py
python -u train_recipe_sweep.py preflight --profile "$PROFILE" --output "$OUTPUT"
python -m torch.distributed.run --standalone --nproc_per_node=2 train_recipe_sweep.py train --profile "$PROFILE" --output "$OUTPUT"
python -u finish_recipe_sweep.py --profile "$PROFILE" --output "$OUTPUT" --suite "$SNAPSHOT_DIR/suite.json"
sha256sum --check --quiet adapter.sha256
