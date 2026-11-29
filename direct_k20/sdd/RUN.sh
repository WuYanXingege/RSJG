#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
interpreter="../.conda/rsjg/bin/python"
"$interpreter" -m direct_k20.sdd.data
"$interpreter" -m direct_k20.sdd.upstream
"$interpreter" -m direct_k20.sdd.finish
