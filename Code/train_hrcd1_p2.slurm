#!/bin/bash -l
#SBATCH --job-name=HRAF_X1536
#SBATCH --partition=convergence
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:a100_7g.80gb:1
#SBATCH --time=48:00:00
#SBATCH --chdir=/home/buiminhquan/CausalUAV/.worktrees/hrcd-hraf/Code
#SBATCH --output=slurm_logs/hrcd1_train_%j.out
#SBATCH --error=slurm_logs/hrcd1_train_%j.err

# Submit after checking the successful real-checkpoint/GPU report.
set -euo pipefail
EXP_NAME="${1:?Missing experiment name}"
MANIFEST_SHA="${2:?Missing manifest SHA256}"
PREFLIGHT_REPORT="${3:?Missing reviewed passing preflight report}"
[[ "$EXP_NAME" =~ ^[A-Za-z0-9][A-Za-z0-9_-]*$ ]] || { echo "Invalid name" >&2; exit 1; }
SNAPSHOT_DIR="$(pwd -P)/experiments/${EXP_NAME}"
source "${SNAPSHOT_DIR}/hrcd1_environment.sh"
python -u "${SNAPSHOT_DIR}/run_hrcd1_experiment.py" --action train \
    --snapshot "$SNAPSHOT_DIR" --manifest-sha256 "$MANIFEST_SHA" --preflight-report "$PREFLIGHT_REPORT"
