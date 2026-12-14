#!/bin/bash -l
set -euo pipefail
SNAPSHOT="${1:?Sealed source}"
OUTPUT="${2:?New output directory}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$SNAPSHOT" YOLO_CONFIG_DIR="$OUTPUT.config/yolo" MPLCONFIGDIR="$OUTPUT.config/mpl"
mkdir -p "$OUTPUT" "$YOLO_CONFIG_DIR" "$MPLCONFIGDIR"
cd "$SNAPSHOT"
module purge
module load gcc/10 cuda/12.1
source /home/buiminhquan/miniconda3/etc/profile.d/conda.sh
conda activate causaluav
sha256sum --check --quiet adapter.sha256
python -u -B prepare_gelan_weights.py --output "$OUTPUT"
python -B -m unittest test_gelan test_sampler_fresh test_recipe_sweep -q
python -B -m unittest discover -s tests -p test_hraf.py -q
export SWEEP_DDP_REPORT="$OUTPUT/wiou_ddp.json"
python -B -m torch.distributed.run --standalone --nproc_per_node=2 preflight_sweep_ddp.py
python -u -B train_sampler_fresh.py preflight --output "$OUTPUT"
python -B -m torch.distributed.run --standalone --nproc_per_node=2 train_sampler_fresh.py train --output "$OUTPUT"
python -u -B finish_recipe_sweep.py --profile A --output "$OUTPUT" --suite "$SNAPSHOT/suite.json"
sha256sum --check --quiet adapter.sha256
