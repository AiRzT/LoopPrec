#!/usr/bin/env bash
# Invoke with bash ncs_lbr/replay.sh from an unpacked project. Keep archived results read-only.
set -euo pipefail
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NVIDIA_TF32_OVERRIDE=0 MPLBACKEND=Agg
export PYTORCH_ALLOC_CONF=expandable_segments:True
export LBR_RESULTS="${1:-replay_data}"
mkdir "$LBR_RESULTS"
d="$LBR_RESULTS"
python -u ncs_lbr/tests.py --output "$d/tests.json"
python -u ncs_lbr/pilot.py --out "$d/pilot" --scales 5 --modes fixed lbr fine old smooth --reps 1 --check --verify
python -u ncs_lbr/strict.py --out "$d/s0" --scales 4 --cases -1 -2 --styles cycle add direct --restart 12 --cap 360 --verbose
python -u ncs_lbr/strict.py --out "$d/m40" --scales 4 5 7 --cases -1 -2 --styles direct --restart 40 --cap 2400 --verify --verbose
python -u ncs_lbr/strict.py --out "$d/g14" --scales 14 --cases -1 --styles packed --modes lbr --restart 16 --cap 12000 --verify --save-field --verbose
python -u ncs_lbr/precision.py --source "$d/g14" --out "$d/polished"
python -u ncs_lbr/figure.py
python -u ncs_lbr/strict.py --out "$d/m16" --scales 4 7 --cases -1 -2 --styles packed --modes fixed lbr carry lbr_carry --restart 16 --cap 4400 --verify
python -u ncs_lbr/strict.py --out "$d/b14" --scales 14 --cases -1 --styles packed --modes fixed --restart 16 --cap 12000 --verify --verbose
python -u ncs_lbr/summarize.py
python -u ncs_lbr/diagnostics.py
