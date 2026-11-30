#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
export CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python_bin=../.conda/rsjg/bin/python
module=direct_k20.sdd.teacher_ablation.study
run_dir=../RSJG_EBJD_assets/experiments/sdd_teacher_ablation_v1
docs=docs/research/sdd_teacher_ablation_v1
branch=experiment/sdd-direct-k20-teacher-ablation-v1
mkdir -p "$run_dir"
exec 9>"$run_dir/controller.lock"
flock -n 9
test "$(git branch --show-current)" = "$branch"
"$python_bin" -m "$module" audit
train() {
    "$python_bin" -u -m "$module" train "$1" >>"$run_dir/$1.log" 2>&1
}
train A-only & a_pid=$!
train B-only & b_pid=$!
a_rc=0
b_rc=0
wait "$a_pid" || a_rc=$?
wait "$b_pid" || b_rc=$?
if (( a_rc )); then train A-only; fi
if (( b_rc )); then train B-only; fi
"$python_bin" -u -m "$module" export >>"$run_dir/export.log" 2>&1
"$python_bin" -m "$module" score
git add -- "$docs"
if ! git diff --cached --quiet; then git commit -m 'Archive SDD paired single-teacher and Full student test results'; fi
git push origin "HEAD:refs/heads/$branch"
git ls-remote --exit-code origin "refs/heads/$branch" >"$run_dir/REMOTE.txt"
test "$(cut -f1 "$run_dir/REMOTE.txt")" = "$(git rev-parse HEAD)"
