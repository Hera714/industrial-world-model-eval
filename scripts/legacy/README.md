# 历史探索脚本

这里归档项目早期 time series forecasting / thermal control 的探索入口，保留研究过程与历史报告的代码来源。当前正式 BOPTEST 评测入口为根目录 [`run_benchmark.py`](../../run_benchmark.py)，配置在 [`configs/benchmark/`](../../configs/benchmark/)，环境与资产准备见[复现指南](../../docs/setup_reproduction.md)。

| 目录 | 历史内容 | 与正式 BOPTEST Benchmark 的区别 |
| --- | --- | --- |
| `time_series_forecasting/` | UCI 楼宇时序预测 MVP、Persistence / 线性 / MLP、简化与官方 PatchTST、TimesFM、残差经验区间、绘图与诊断 | 主要是历史观测驱动的预测研究，不等同于动作条件模型的 BOPTEST 闭环控制 |
| `thermal_control/` | 自建热工环境、规则控制、已知方程 MPC、系统辨识、LQR、限幅与故障演示、配对绘图 | 使用教学热工环境和其成本定义；不可与 boptest prediction control BOPTEST 指标直接比较 |

## 运行方式与历史兼容性

从**仓库根目录**运行归档入口，例如 `python scripts/legacy/thermal_control/run_thermal_environment_demo.py`。迁移仅调整模块搜索路径、`__file__` 根目录和脚本引用，没有改变实验参数、模型或原有输出位置。CWD 相对路径仍按仓库根目录解释。

`time_series_forecasting/run_forecasting_intervals.py` 的 `residual_interval` 仍供归档脚本和 `tests/test_intervals.py` 使用；引用路径已同步更新。time series forecasting 额外依赖 matplotlib、scikit-learn、TimesFM，以及 `external/PatchTST` 等上游代码；这些并非短 Benchmark 的必需依赖。

这些文件属于**历史参考**，不保证所有探索实验可在只有 Benchmark 最小依赖的环境中独立运行。部分早期脚本的输出目录为 `reports/time_series_forecasting/forecast_diagnostics_and_intervals`、`reports/time_series_forecasting/baselines` 或 `reports/time_series_forecasting/baseline_results`，已归档产物后来整理至 `reports/time_series_forecasting/`；本轮保留原脚本输出语义，不悄悄修订历史协议。运行训练或绘图脚本可能覆盖其原有输出，请使用独立工作副本。

原有 `reports/` 文档中的根目录脚本命令是当时的记录。本轮保留报告正文与图表不变；若要运行旧命令，请将入口映射如下：

| 原入口 | 当前入口 |
| --- | --- |
| `run_week1_*.py`、`plot_week1_*.py`、`run_appliances_forecasting.py` | `scripts/legacy/time_series_forecasting/<原文件名>` |
| `run_official_patchtst.py`、`run_patchtst_intervals.py`、`plot_official_patchtst.py` | `scripts/legacy/time_series_forecasting/<原文件名>` |
| `run_week2_*.py`、`plot_week2_*.py` | `scripts/legacy/thermal_control/<原文件名>` |

历史 `run_manifest.json` 和 `week1_code_hashes.json` 记录当时的文件路径及内容哈希，继续原样保留；它们不是本次整理后的源码清单。需要核验当时字节时，应检出整理前提交 `3470b22c31647cb3e4a28744f5eecb09e21c2211`，不能用迁移后文件的哈希冒充旧清单通过。正式 boptest prediction control 冻结配置、数据、检查点和评测代码未因归档改变。

无需执行这些脚本即可运行正式 Benchmark；正式流程及其离线测试见[项目首页](../../README.md#quick-start)。
