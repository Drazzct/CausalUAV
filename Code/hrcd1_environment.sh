# Shared environment for the immutable HRCD-1 runners.
set -euo pipefail
: "${SLURM_JOB_ID:?Use a compute-node Slurm allocation}"
module purge
module load gcc/10 cuda/12.1
source /home/buiminhquan/miniconda3/etc/profile.d/conda.sh
conda activate causaluav
export PYTHONPATH="${SNAPSHOT_DIR}${PYTHONPATH:+:${PYTHONPATH}}"
export PYTHONDONTWRITEBYTECODE=1
export YOLO_CONFIG_DIR="$(pwd -P)/.ultralytics_config"
export MPLCONFIGDIR="$(pwd -P)/.matplotlib"
mkdir -p "$YOLO_CONFIG_DIR" "$MPLCONFIGDIR"
python --version
nvidia-smi
printf 'Host: %s\nJob: %s\nStart: %s\nCPUs: %s\nGPUs: %s\nMemory/node MB: %s\n' \
    "$(hostname)" "$SLURM_JOB_ID" "$(date -Is)" "${SLURM_CPUS_PER_TASK:-unknown}" \
    "${SLURM_JOB_GPUS:-unknown}" "${SLURM_MEM_PER_NODE:-unknown}"
