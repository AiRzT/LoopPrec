#!/usr/bin/env bash
# In a clean extraction on a Linux node with two allocated GPUs.
set -eu
if test -e cache/s14_-1 || test -e cache/s1_-1; then
  echo "Use a fresh extraction for an uncached run." >&2
  exit 2
fi
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NCS_AMG_THREADS=5
export NVIDIA_TF32_OVERRIDE=0 PYTORCH_ALLOC_CONF=expandable_segments:True
mkdir -p replay14
python -u ncs_amg14/build.py 1 --workers 1 --check
python -u ncs_amg14/solve.py 1 --check --out replay14/checkgpu.json
python -u ncs_amg14/build.py 14 --workers 3
python -u ncs_amg14/solve.py 14 --out replay14/amg14.json
python -u ncs_amg14/evaluate.py cache/s14_-1/field.npy replay14

