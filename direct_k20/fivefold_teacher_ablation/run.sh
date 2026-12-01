#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python_bin=../.conda/rsjg/bin/python
for fold in univ hotel zara2; do
    DK20_ABLATION_FOLD="$fold" "$python_bin" -m direct_k20.fivefold_teacher_ablation.check
done
"$python_bin" -m direct_k20.fivefold_teacher_ablation.controller
