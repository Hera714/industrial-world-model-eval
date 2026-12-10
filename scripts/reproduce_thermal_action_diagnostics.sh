#!/usr/bin/env bash
# 总说明：重现固定动作响应与测试工况分解；复用冻结数据和检查点，不重新训练。
set -euo pipefail
cd "$(dirname "$0")/.."
evaluation_python="${EVALUATION_PYTHON:-python}"
"$evaluation_python" scripts/analyze_action_response.py
"$evaluation_python" scripts/decompose_thermal_prediction_errors.py
"$evaluation_python" scripts/plot_thermal_action_diagnostics.py
"$evaluation_python" -m unittest tests.test_thermal_diagnostics
"$evaluation_python" scripts/check_thermal_action_diagnostics.py
