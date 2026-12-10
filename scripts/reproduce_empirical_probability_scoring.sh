#!/usr/bin/env bash
# 总说明：评分已冻结的三成员测试预测，不训练、不调整区间，也不假设正态 NLL。
set -euo pipefail
cd "$(dirname "$0")/.."
evaluation_python="${EVALUATION_PYTHON:-python}"
"$evaluation_python" scripts/score_empirical_probability.py
"$evaluation_python" scripts/plot_empirical_probability_scoring.py
"$evaluation_python" -m unittest tests.test_probabilistic tests.test_summary
"$evaluation_python" scripts/check_empirical_probability_scores.py
