#!/bin/bash -l
#SBATCH --job-name=HRAF_Preflight
#SBATCH --partition=convergence
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:a100_7g.80gb:1
#SBATCH --time=01:00:00
#SBATCH --chdir=/home/buiminhquan/CausalUAV/.worktrees/hrcd-hraf/Code
#SBATCH --output=slurm_logs/hrcd1_preflight_%j.out
#SBATCH --error=slurm_logs/hrcd1_preflight_%j.err

set -euo pipefail
EXP_NAME="${1:?Missing experiment name}"
MANIFEST_SHA="${2:?Missing manifest SHA256}"
[[ "$EXP_NAME" =~ ^[A-Za-z0-9][A-Za-z0-9_-]*$ ]] || { echo "Invalid name" >&2; exit 1; }
# sbatch spools this script: locate the snapshot by explicit name and --chdir.
SNAPSHOT_DIR="$(pwd -P)/experiments/${EXP_NAME}"
source "${SNAPSHOT_DIR}/hrcd1_environment.sh"
python -u "${SNAPSHOT_DIR}/run_hrcd1_experiment.py" --action preflight \
    --snapshot "$SNAPSHOT_DIR" --manifest-sha256 "$MANIFEST_SHA"
