# Industrial World Model Evaluation

**Action-conditioned Dynamics · Multi-step Prediction · MPC · Closed-loop Evaluation**

基于 [BOPTEST](https://github.com/ibpsa/project1-boptest) 楼宇物理仿真、动作条件动力学模型与模型预测控制（MPC）的统一评测项目。核心问题是：**预测误差更低的世界模型，是否一定能够实现更好的规划控制？** 项目将状态预测、固定计划排序与真实仿真反馈下的闭环控制分别评测，用配置、轨迹、模型哈希和确定性指标追溯结果。


## 项目亮点

| 已完成工作 | 规模与口径 |
| --- | --- |
| BOPTEST 数据采集 | 18 个时间块，5,184 条观测—动作记录，**含历史上下文**；训练有效目标为 **1,536** |
| 动力学建模 | 5 类模型、11 个模型实例：Persistence、ARX，以及 MLP / GRU / Residual MLP 各 3 个训练种子 |
| Random Shooting MPC | 每次 256 条候选动作序列、12 步预测时域，15 分钟重新规划 |
| 闭环控制 | 204 回合，**包含 17 个 embedded 内置控制参考回合**；39,168 个有效评分步 |
| 固定计划排序 | 11 个模型 × 8 个日期 × 12 条固定计划 = **1,056 次计划评分**，不是闭环回合 |
| 实验工程 | YAML 配置与资产校验、统一 Runner、Docker、MLflow 追踪、LangGraph 受约束编排 |

规模依据：[BOPTEST 实验报告](reports/boptest_prediction_control/evaluation_report.md)、[数据协议](docs/boptest_evaluation_protocol.md)、[流水线](reports/benchmark_engineering/evaluation_report.md)和 [Agent 报告](reports/agent_orchestration/agent_evaluation_report.md)。

## 系统架构

```mermaid
flowchart LR
    U["YAML / Agent Request"] --> V["配置、资产与白名单校验"]
    V --> R["Benchmark Runner"]
    R --> M["World Model + MPC"]
    M --> B["BOPTEST API / FMU"]
    B --> E["轨迹与确定性评测"]
    E --> T["独立 run 产物 / 实验追踪"]
    T --> Q["结果审核与报告"]
```

模型用于预测动作后果；实际环境状态由 BOPTEST 推进。Agent 提出配置和工具调用，执行预算、白名单与人工审批由程序约束，指标不由大模型生成。见[架构说明](docs/architecture.md)、[统一运行协议](docs/benchmark_protocol.md)和 [Agent 协议](docs/agent_protocol.md)。

## 世界模型与规划

| 模型 | 建模方式 | 动作响应 |
| --- | --- | --- |
| Persistence | 保持最近状态的惯性基线 | 不实际学习动作响应 |
| ARX | 线性动作条件预测 | 历史观测、动作和外生变量 |
| MLP | 非线性历史映射 | 展平历史窗口后预测下一步 |
| GRU | 循环时序表征 | 用序列隐藏状态预测下一步 |
| Residual MLP | 预测状态增量，能耗单独输出 | 历史映射加状态残差 |

所有模型采用统一接口：输入过去 16 步 × 12 维历史特征，预测下一步 5 个公开观测及区间电耗；归一化参数仅在训练时间块拟合，并基于验证集早停。

规划器采用 Random Shooting MPC：每次决策采样 256 条候选动作序列（温度设定值 18–24 °C），使用世界模型前瞻递推 12 步（3 小时），选择综合代价（舒适度偏差、能耗与动作平滑度加权）最低计划的首步动作执行，并在获取 BOPTEST 真实反馈后滚动重规划（异常或无有效候选时平滑回退至内置控制器）。完整协议定义见[评测协议](docs/boptest_evaluation_protocol.md)。

## 评测协议

```mermaid
flowchart LR
    H["共同历史 / 冻结协议"] --> P["Open-loop Prediction<br/>观测误差与多步递推"]
    H --> F["Fixed-plan Ranking<br/>相同候选计划的成本、排序与 regret"]
    H --> C["Closed-loop Control<br/>真实仿真反馈 / 滚动 MPC"]
    P --> A["分别解释预测、选择和控制能力"]
    F --> A
    C --> A
```

| 层级 | 实际评测内容 | 主要输出 |
| --- | --- | --- |
| Open-loop Prediction | 固定记录动作下，teacher forcing / free running；1、5、10、20 步 | 逐变量 MAE / RMSE、有效比例、物理警告 |
| Fixed-plan Ranking | 同日期相同历史与天气，评价 12 条实际策略计划的 5 小时成本 | 排序一致性、regret、有效计划数和可选日期数 |
| Closed-loop Control | 模型接入相同预算 MPC，动作在 BOPTEST 执行 | 舒适度、能耗、动作变化成本、决策耗时和 fallback |

预测误差、计划排序与闭环成本不能互相替代。regret 必须连同有效候选和可选日期数解释，无候选日期不填零 regret。见[固定计划排序说明](reports/boptest_prediction_control/results/residual_mlp/policy_ranking/acceptance_notes.md)。

## 主要结果

实验结果表明，开环预测误差排序与闭环控制性能排序存在显著差异，仅依赖开环预测误差不足以指导控制模型选型。

下表汇总了三个主要参考日期（day 160、292、340）上的代表性模型实例均值（温度 RMSE 为 20 步 / 5 小时末端开环预测误差；闭环指标来自 12 步滚动 MPC 实测）：

| 模型实例 | 温度 RMSE ↓ | 闭环综合成本 ↓ | 能耗 ↓ | 舒适偏差 ↓ |
| --- | ---: | ---: | ---: | ---: |
| ARX | 0.716 °C | 61.00 | 33.67 kWh | 18.03 °C·h |
| Persistence | 1.014 °C | 171.74 | 72.94 kWh | 34.65 °C·h |
| MLP，seed 43 | 1.170 °C | 46.79 | 28.33 kWh | 13.66 °C·h |
| Residual MLP，seed 44 | 1.518 °C | 42.43 | 38.46 kWh | 3.84 °C·h |

综合成本是舒适度、能耗和动作变化的加权实验评分，**不是实际电费**。

![原始报告中的预测误差与闭环成本对照](reports/boptest_prediction_control/results/consistency/prediction_vs_control.png)

线性模型 ARX 取得了最低的 20 步开环温度预测误差（0.716 °C），但在闭环 MPC 控制中表现逊于非线性模型；而状态增量建模的 Residual MLP（seed 44）虽然开环末端 RMSE 较高，却在闭环滚动控制中实现了最低的综合成本（42.43）与最优热舒适度（3.84 °C·h）。全部 11 个模型实例、逐日期结果与配对案例见 [BOPTEST 报告](reports/boptest_prediction_control/evaluation_report.md)及[一致性案例](reports/boptest_prediction_control/results/consistency/cases.md)。完整数据与统计分析入口：

- [204 个闭环回合的完整比较表](reports/boptest_prediction_control/results/residual_mlp/control_comparison.csv)
- [1,056 次固定计划评分的验收汇总](reports/boptest_prediction_control/results/residual_mlp/policy_ranking/acceptance_summary.csv)
- [日期块配对 bootstrap 与小样本边界](reports/boptest_prediction_control/results/bootstrap/README.md)
- [全项目结果与来源索引](reports/agent_orchestration/agent_evaluation_report.md)

<a id="quick-start"></a>

## 快速开始

### 1. 环境准备与离线测试

推荐 Linux / WSL 2、**Python 3.11**。完整环境、BOPTEST 服务、FMU 构建、权重下载、长实验、容器和故障排查见[复现指南](docs/setup_reproduction.md)。

```bash
# 在项目根目录准备独立 CPU 环境
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r deployment/benchmark/requirements.lock

# 仅校验配置结构，不访问网络、不校验资产文件
python -c 'from benchmark.config import load_config; load_config("configs/benchmark/boptest_smoke.yaml", verify_files=False); print("配置结构校验通过；尚未校验资产")'

# 离线短单元测试，不需要运行 BOPTEST 服务
python -m unittest tests.test_metrics tests.test_boptest_control \
  tests.test_boptest_fallback tests.test_agent_errors tests.test_agent_eval \
  tests.test_agent_schemas tests.test_agent_react_guard tests.test_intervals
```

### 2. 轻量级离线结果核验（约 419 KiB 冻结产物）

无需启动 BOPTEST 服务或下载模型检查点，即可一键重算 5 类模型、11 个实例、204 个闭环回合及 1,056 次计划评分的核心统计指标：

```bash
python -m pip install numpy pandas PyYAML matplotlib
bash scripts/reproduce_main_results.sh --plot
```

脚本读取 `reports/boptest_prediction_control/` 下的冻结结果表并校验 [SHA256 清单](configs/benchmark/manifests/offline_results_migrated.json)，所有重算 CSV、图表与 `verification.json` 均输出至独立的 `.local/offline-results/verified-*/` 目录（支持 `--output <目录>` 指定输出路径），不覆盖原始归档数据。

### 3. 完整 BOPTEST 闭环仿真评测

启动 BOPTEST **v0.9.0**（`bestest_hydronic_heat_pump`）并准备冻结资产后，执行以下命令运行闭环评测并生成可追溯运行记录：

```bash
curl --noproxy '*' -fsS http://127.0.0.1/testcases

# 完整配置和资产校验；不推进仿真
python scripts/validate_benchmark.py --config configs/benchmark/boptest_smoke.yaml

# Persistence、ARX 和 embedded 的短 Benchmark
python run_benchmark.py --config configs/benchmark/boptest_smoke.yaml
```

新结果写入独立的 `reports/runs/<run-id>/`，包含配置、版本、输入哈希、指标、轨迹、日志和失败上下文。将 `<run-id>` 替换为实际目录名后检查：

```bash
python scripts/check_benchmark_run.py --run reports/runs/<run-id>
```

完整环境与资产准备见[复现指南](docs/setup_reproduction.md)。

GitHub Actions 执行静态检查和上述短单元测试；完整服务集成需另行准备 BOPTEST 和冻结资产，再执行 `BOPTEST_INTEGRATION=1 python -m unittest tests.test_benchmark_integration`。

## 仓库结构

```text
run_benchmark.py  正式统一运行入口
benchmark/        配置校验、模型加载、运行、产物与追踪
models/           预测基线及动作条件动力学模型
controllers/      规则、LQR 与 MPC
simulators/       热工、Industrial Benchmark 与 BOPTEST 适配器
evaluators/       预测、rollout、鲁棒性、计划排序与闭环评测
metrics/          预测、控制及有效性指标
agents/           请求解析、工具门禁、配置生成、编排与结果审核
configs/          冻结模型、环境、实验和 Benchmark 配置
data/             采集、预处理、时间切分与已保存数据
reports/          原始轨迹、指标、图表及研究报告
scripts/          采集、训练、评测、校验和复现辅助入口
  legacy/time_series_forecasting/   历史时序预测探索
  legacy/thermal_control/   自建热工环境与控制探索
deployment/       BOPTEST、Benchmark 和 Agent 容器配置
docs/             架构、协议、资产和复现文档
tests/            单元、集成与回归测试
.github/          自动化检查
```

早期探索脚本见[历史脚本说明](scripts/legacy/README.md)。它们保留研究过程，当前 BOPTEST 推荐入口是 `run_benchmark.py`。目录和当前命令已按技术内容命名；旧路径、历史冻结清单及原版配置的追溯方式见[路径迁移说明](docs/path_migration.md)。

## 研究范围与协议说明

- **实验场景边界：** BOPTEST 评测基于单一暖通热泵案例及特定季节日期块（含观测噪声与传感器缺失扰动测试），旨在提供可控的动力学模型—控制一致性研究基准。
- **Agent 编排定位：** 本地 Agent（基于 Qwen2.5-1.5B-Instruct 与 LangGraph）定位为受白名单与预算约束的实验配置生成及调度助手；在 20 条开发测试集上，规则流程与本地 LLM 配合固定编排均准确完成了 6/6 条合法请求的仿真与审批（无约束自主首步工具选择准确率为 7/20），详见 [Agent 评测](reports/agent_orchestration/agent_eval.md)。
- **资产与许可说明：** 外部资产构建要求与保存策略见[复现指南](docs/setup_reproduction.md)与[产物保存策略](docs/artifact_policy.md)。第三方参考实现（[BOPTEST v0.9.0](https://github.com/ibpsa/project1-boptest/tree/v0.9.0)、[UCI Appliances Energy Prediction](https://doi.org/10.24432/C5VC8G)、[PatchTST](https://github.com/yuqinie98/PatchTST)、[TimesFM](https://github.com/google-research/timesfm)、[Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct)）分别遵循其上游开源条款，全仓代码许可状态与第三方归属明细见[第三方来源与许可说明](docs/third_party.md)。
