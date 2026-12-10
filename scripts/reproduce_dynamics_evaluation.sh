#!/usr/bin/env bash
# 总说明：使用一个冻结配置复现 dynamics evaluation 热工主评测、表格、图、报告及验收记录。
set -euo pipefail
cd "$(dirname "$0")/.."
# 使用当前已激活的 mvp Python；必要时通过 EVALUATION_PYTHON 指定解释器。
evaluation_python="${EVALUATION_PYTHON:-python}"
week5_config="${1:-configs/experiments/thermal_rollout_evaluation.yaml}"
week5_device="${2:-cpu}"
"$evaluation_python" scripts/evaluate_thermal_predictions.py --config "$week5_config" --device "$week5_device" --stage reproduce
