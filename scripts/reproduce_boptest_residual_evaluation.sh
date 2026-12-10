#!/usr/bin/env bash
# 总说明：残差MLP补充实验复现，原模型和冻结数据须已就位，真实闭环需要本地BOPTEST。
set -euo pipefail
cd "$(dirname "$0")/.."
week6_python="${WEEK6_PYTHON:-python}"
"$week6_python" scripts/check_boptest_frozen_protocol.py
"$week6_python" scripts/train_boptest_residual_extension.py
export BOPTEST_MODELS_MANIFEST=reports/boptest_prediction_control/results/residual_mlp/models.json
export BOPTEST_OPEN_OUTPUT=reports/boptest_prediction_control/results/residual_mlp/open_loop
"$week6_python" scripts/evaluate_boptest_open_loop.py
"$week6_python" scripts/run_boptest_closed_loop.py
"$week6_python" scripts/run_boptest_closed_loop.py --goal-shift
"$week6_python" scripts/run_boptest_closed_loop.py --robustness
"$week6_python" scripts/summarize_boptest_residual_extension.py
"$week6_python" scripts/rank_boptest_residual_fixed_plans.py
"$week6_python" scripts/plot_boptest_residual_comparison.py
