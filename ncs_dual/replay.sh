#!/usr/bin/env bash
# Run from the root of a fresh extraction with exactly two allocated GPUs visible.
set -euo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NCS_AMG_THREADS=5
export NVIDIA_TF32_OVERRIDE=0 PYTORCH_ALLOC_CONF=expandable_segments:True
dest=replay_dual
if [[ -e "$dest" ]]; then
    echo 'Choose a fresh extraction to keep existing results.' >&2
    exit 2
fi
python -c 'import torch; assert torch.cuda.device_count()==2, "Expose exactly two GPUs"'
mkdir "$dest"
python -u ncs_dual/run.py 2 --geometry-only --out "$dest/geometry.json"
python -u ncs_dual/run.py 2 --validate --out "$dest/check.json"
extra=()
if [[ -n "${AMG_FIELD:-}" ]]; then extra=(--amg-field "$AMG_FIELD"); fi
python -u ncs_dual/run.py 14 --out "$dest/lbr14.json" --field "$dest/field.npy" "${extra[@]}"
python -u ncs_dual/sample.py "$dest/field.npy" "$dest" .
if [[ "${RUN_SINGLE:-1}" == 1 ]]; then
    gpu_list="${CUDA_VISIBLE_DEVICES:-0,1}"
    CUDA_VISIBLE_DEVICES="${gpu_list%%,*}" python -u ncs_dual/single.py "$dest" "$dest/field.npy"
fi
python ncs_dual/report.py "$dest"

