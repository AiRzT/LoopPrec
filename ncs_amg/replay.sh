#!/usr/bin/env bash
# Run inside a previously allocated single-GPU environment from the bundle root.
set -eu
out=${1:-replay_amg}
mkdir "$out"
mkdir "$out/matched" "$out/direct"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NVIDIA_TF32_OVERRIDE=0
python -u ncs_amg/count_slots.py "$out"
for s in 4 5 7; do
  for c in -1 -2; do
    order="amg lbr"
    if { [ "$s" -eq 5 ] && [ "$c" -eq -1 ]; } || { [ "$s" -ne 5 ] && [ "$c" -eq -2 ]; }; then
      order="lbr amg"
    fi
    for m in $order; do
      python -u ncs_amg/compare.py "$s" "$c" "$m" --out "$out/matched"
    done
    if [ "$s" -eq 7 ]; then
      python -u ncs_amg/compare.py "$s" "$c" lbr --direct --out "$out/direct"
      python -u ncs_amg/compare.py "$s" "$c" fixed --out "$out/matched"
    fi
  done
done
python ncs_amg/summarize.py "$out"
python ncs_amg/figure.py "$out"

