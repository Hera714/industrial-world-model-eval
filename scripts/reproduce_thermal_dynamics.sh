#!/usr/bin/env bash
# 总说明：从项目根目录依序复现 action conditioned dynamics，任何阶段失败立即停止。
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
export CUBLAS_WORKSPACE_CONFIG=:4096:8
run_dir="reports/action_conditioned_dynamics/results/reproduction/$(date +%Y%m%d_%H%M%S)_$$"
mkdir -p "$run_dir"
# 记录真实执行版本及工作区，便于识别未提交代码。
git rev-parse HEAD > "$run_dir/commit.txt"
git status --short > "$run_dir/worktree.txt"
git diff --binary > "$run_dir/tracked_changes.patch"
python -m pip freeze > "$run_dir/requirements.txt"
for script in collect_thermal_transitions train_thermal_dynamics evaluate_thermal_dynamics plot_thermal_action_response compare_thermal_mpc_models; do
    python "scripts/$script.py" 2>&1 | tee "$run_dir/$script.log"
done
printf 'action conditioned dynamics reproduction completed. Logs: %s\n' "$run_dir"
