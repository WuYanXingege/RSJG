#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
export CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
exec ../.conda/rsjg/bin/python -u -m direct_k20.sdd.objective_ablation.controller
