#!/usr/bin/env bash
# 总说明：复现 dynamics evaluation 已冻结主实验和扩展；不重新训练、不重新冻结资产。
set -euo pipefail
cd "$(dirname "$0")/.."
# 先生成原始模型与独立投影模型输出，再复算投影前后诊断。
python scripts/evaluate_thermal_predictions.py --stage all --device cpu
python scripts/evaluate_thermal_predictions.py --stage rollout --config configs/experiments/thermal_state_projection.yaml --device cpu
python scripts/check_thermal_state_projection.py
# IB 使用独立信息集与原生尺度，不混入热工主表。
python scripts/evaluate_industrial_benchmark_dynamics.py
python scripts/check_dynamics_evaluation_extensions.py
python scripts/check_thermal_rollout.py
# 可选补充区间：按完整 episode 分组重采样，固定训练种子集合。
python scripts/bootstrap_thermal_rollout.py
python scripts/bootstrap_thermal_rollout.py --folder reports/dynamics_evaluation/results/projection/rollout
python scripts/bootstrap_thermal_rollout.py --folder reports/dynamics_evaluation/results/ib_history
python -m unittest tests.test_dynamics_extensions tests.test_validity tests.test_thermal_rollout tests.test_thermal_prediction tests.test_metrics tests.test_dynamics_api tests.test_physics_constraints
