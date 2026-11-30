#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/../.."
python_bin=../.conda/rsjg/bin/python
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
"$python_bin" -m direct_k20.eth_teacher_ablation.common
"$python_bin" -m direct_k20.eth_teacher_ablation.check
"$python_bin" -m direct_k20.eth_teacher_ablation.shuffle
"$python_bin" -m direct_k20.eth_teacher_ablation.controller
