#!/usr/bin/env bash
# 总说明：独立复现验证集校准和测试集固定区间评价，不改写主协议结果。
set -euo pipefail
cd "$(dirname "$0")/.."
evaluation_python="${EVALUATION_PYTHON:-python}"
# 先将验证集参数持久化；测试阶段拒绝配置、参数或相关代码被悄悄更改。
"$evaluation_python" scripts/calibrate_thermal_intervals.py --phase calibrate
"$evaluation_python" scripts/calibrate_thermal_intervals.py --phase evaluate
"$evaluation_python" scripts/plot_thermal_interval_calibration.py
"$evaluation_python" -m unittest tests.test_calibration
"$evaluation_python" scripts/check_thermal_interval_calibration.py
