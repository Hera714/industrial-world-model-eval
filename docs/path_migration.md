# 功能命名与历史路径追溯

此次迁移以提交 `ff6326231f6a35d640d409014385d149dbd6741c` 为基线，仅调整工业世界模型仓库的路径及当前入口引用，不产生新实验，不改变原始数据、权重、统计结果或历史运行身份。

## 报告目录

| 原路径 | 当前路径 | 内容 |
|---|---|---|
| `reports/week1` | `reports/time_series_forecasting` | 时序预测、诊断、区间与基础模型比较 |
| `reports/week2` | `reports/thermal_control` | 热工环境、辨识与控制器比较 |
| `reports/week3` | `reports/simulator_baselines` | 模拟器接口与基线 |
| `reports/week4` | `reports/action_conditioned_dynamics` | 动作条件动力学与热工模型 |
| `reports/week5` | `reports/dynamics_evaluation` | 递推预测、校准、诊断与概率评分 |
| `reports/week6` | `reports/boptest_prediction_control` | BOPTEST 预测、计划排序与闭环控制 |
| `reports/week7` | `reports/benchmark_engineering` | 统一评测、回归与工程记录 |
| `reports/week8` | `reports/agent_orchestration` | 智能体编排与工具调用评测 |

报告内的 `week1_p1` 改为 `forecast_diagnostics_and_intervals`，`week1_p2` 改为 `foundation_model_comparison`。现行阶段报告文件改为 `evaluation_report.md` 或 `agent_evaluation_report.md`。完整逐文件映射见 [迁移清单](../reports/path_rename_manifest.json)。

## 当前入口

- 轻量主结果验证：`bash scripts/reproduce_main_results.sh`。
- BOPTEST 开环：`scripts/evaluate_boptest_open_loop.py`；闭环：`scripts/run_boptest_closed_loop.py`。
- 预测与控制关联：`scripts/analyze_prediction_control_consistency.py`。
- 热工递推流水线：`scripts/run_dynamics_evaluation_pipeline.py`。
- 统一配置：`configs/benchmark/boptest_full_benchmark.yaml`。
- 固定协议配置：`configs/experiments/boptest_frozen_evaluation.yaml`。
- 旧环境变量 `WEEK6_MODELS_MANIFEST`、`WEEK6_OPEN_OUTPUT` 改为 `BOPTEST_MODELS_MANIFEST`、`BOPTEST_OPEN_OUTPUT`。

CLI、Shell、测试模块、导入、当前 YAML/JSON 和文档链接同步迁移。绝大多数脚本仍是原实验入口，运行完整实验的成本和服务要求没有改变。

## 冻结证据与路径解析

`reports/`、原始/处理后数据、模型权重、历史代码快照、MLflow 元数据、日志、冻结结果表保持字节不变。历史代码快照只随外层报告目录移动，其内部文件名和内容保留。历史协议 ID、随机种子、时间戳和运行 ID 保留。

`benchmark.paths.resolve_path` 将历史清单中的路径解析为当前资产位置；它不修改清单，也不替换 Python 标准库行为。`benchmark.paths.evidence_path` 用于旧哈希锁验证：若当前代码或配置已经修改，明确读取 `reports/path_migration/originals/` 下的基线原版。原版仅认证当时的冻结输入，不认证迁移后的运行代码。当前文件的哈希由迁移清单独立记录。

`configs/benchmark/manifests/offline_results.json` 保留原始字节；当前轻量验证使用独立的 `offline_results_migrated.json`。其来源提交、原清单路径和迁移来源均有记录，不能视为重新执行实验的证据。

历史报告正文中的旧链接和旧命令按原样保留，阅读时使用逐文件映射；需要原环境执行历史快照时，应检出相应历史提交。当前 README 和当前文档使用新路径。

## 验证与哈希边界

```bash
bash scripts/reproduce_main_results.sh
python -m unittest tests.test_offline_results tests.test_path_migration
python scripts/check_path_migration.py --output .local/path-migration-verification.json
```

迁移清单记录修改前后 Git blob SHA1、可获取文件的 SHA256、大小、原版副本和冻结标志。未实体下载的大资产保留原 Git blob 身份，SHA256 使用 `null` 并明确标注待完整检出，不能将此解释为本地已计算其 SHA256。

CI 完整检出后逐文件重算 Git blob 与 SHA256，校验所有冻结资产仍为原 blob，导出带前后 SHA256 的 `path-migration-sha256` 构件。严格命令遇到任何缺失文件即失败；`--allow-missing` 仅供局部检出审计，不用于 CI。原始历史清单保持不变，完整字节核验报告作为独立交付。

## 已存在的历史校验限制

抽查本地可读历史锁的 221 条引用时，发现 3 条在迁移基线中已经不匹配：`calibration/calibration_snapshot.json` 的 `models/dynamics_base.py` 源码哈希，以及 `reproduction/20261124_225921_408633/run_manifest.json`、`reproduction/20261124_230352_341929/run_manifest.json` 对原阶段报告的哈希。已用迁移前原版备份逐项确认，原锁、原报告和原源码均未为消除差异而改写。迁移字节一致性通过不等于这些旧快照可用当前代码重新通过历史验收；相应复现仍需当时提交和依赖。

本次不重新训练模型、不启动完整 BOPTEST 仿真、不清理 Git 历史、不批量删除资产。
