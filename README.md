# Industrial World Model Evaluation

**Action-conditioned Dynamics · Multi-step Prediction · MPC · Closed-loop Evaluation**

基于 [BOPTEST](https://github.com/ibpsa/project1-boptest) 楼宇物理仿真、动作条件动力学模型与模型预测控制（MPC）的统一评测项目。核心问题是：**预测误差更低的世界模型，是否一定能够实现更好的规划控制？** 项目将状态预测、固定计划排序与真实仿真反馈下的闭环控制分别评测，用配置、轨迹、模型哈希和确定性指标追溯结果。


## Highlights

| 已完成工作 | 规模与口径 |
| --- | --- |
| BOPTEST 数据采集 | 18 个时间块，5,184 条观测—动作记录，**含历史上下文**；训练有效目标为 **1,536** |
| 动力学建模 | 5 类模型、11 个模型实例：Persistence、ARX，以及 MLP / GRU / Residual MLP 各 3 个训练种子 |
| Random Shooting MPC | 每次 256 条候选动作序列、12 步预测时域，15 分钟重新规划 |
| 闭环控制 | 204 回合，**包含 17 个 embedded 内置控制参考回合**；39,168 个有效评分步 |
| 固定计划排序 | 11 个模型 × 8 个日期 × 12 条固定计划 = **1,056 次计划评分**，不是闭环回合 |
| 实验工程 | YAML 配置与资产校验、统一 Runner、Docker、MLflow 追踪、LangGraph 受约束编排 |

规模依据：[BOPTEST 实验报告](reports/boptest_prediction_control/evaluation_report.md)、[数据协议](docs/boptest_evaluation_protocol.md)、[流水线](reports/benchmark_engineering/evaluation_report.md)和 [Agent 报告](reports/agent_orchestration/agent_evaluation_report.md)。

## System Architecture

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

## World Models and Planning

| 模型 | 建模方式 | 动作响应 |
| --- | --- | --- |
| Persistence | 保持最近状态的惯性基线 | 不实际学习动作响应 |
| ARX | 线性动作条件预测 | 历史观测、动作和外生变量 |
| MLP | 非线性历史映射 | 展平历史窗口后预测下一步 |
| GRU | 循环时序表征 | 用序列隐藏状态预测下一步 |
| Residual MLP | 预测状态增量，能耗单独输出 | 历史映射加状态残差 |

模型使用统一接口：16 步 × 12 特征的历史输入，预测下一步 5 个公开观测及区间电耗。训练尺度仅在训练时间块拟合，验证集早停。

Random Shooting MPC 采样 **256 条动作序列**，用世界模型递推 **12 步（3 小时）**，选择最低预测成本计划的第一个动作；在 BOPTEST 获取真实反馈后重新规划。动作设定值为 18–24 °C，成本综合舒适度、能耗和动作变化；无有效候选、超时或异常时释放到内置控制。Persistence 虽接入相同接口，但不能据此视为学会了动作响应。完整定义见[评测协议](docs/boptest_evaluation_protocol.md)。

## Evaluation Protocol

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

## Main Results

**预测排序与控制排序可能不同，需要通过固定计划评价和真实仿真闭环分别验证。** 这不意味着任意模型在所有条件下最优，也不构成因果解释。

以下保留原报告的代表性实例，均为主要参考日期 **day 160、292、340** 的均值。温度 RMSE 是 **20 步（5 小时）末端预测误差**；闭环指标来自另一项 **12 步滚动 MPC** 实验，目标、动作分布和反馈不同。MLP / Residual MLP 行是指定种子的实例，**不是模型家族均值**，不用于比较家族总体优劣。

| 模型实例 | 温度 RMSE ↓ | 闭环综合成本 ↓ | 能耗 ↓ | 舒适偏差 ↓ |
| --- | ---: | ---: | ---: | ---: |
| ARX | 0.716 °C | 61.00 | 33.67 kWh | 18.03 °C·h |
| Persistence | 1.014 °C | 171.74 | 72.94 kWh | 34.65 °C·h |
| MLP，seed 43 | 1.170 °C | 46.79 | 28.33 kWh | 13.66 °C·h |
| Residual MLP，seed 44 | 1.518 °C | 42.43 | 38.46 kWh | 3.84 °C·h |

综合成本是舒适度、能耗和动作变化的加权实验评分，**不是实际电费**。完整 11 个实例、逐日期结果与配对案例见 [BOPTEST 报告](reports/boptest_prediction_control/evaluation_report.md)及[一致性案例](reports/boptest_prediction_control/results/consistency/cases.md)。

![原始报告中的预测误差与闭环成本对照](reports/boptest_prediction_control/results/consistency/prediction_vs_control.png)

上图直接引用原有结果图，本次整理未重新生成或修改实验数值。跨日期均值只能作描述，不能确定排序反转的原因。详细证据入口：

- [204 个闭环回合的完整比较表](reports/boptest_prediction_control/results/residual_mlp/control_comparison.csv)
- [1,056 次固定计划评分的验收汇总](reports/boptest_prediction_control/results/residual_mlp/policy_ranking/acceptance_summary.csv)
- [日期块配对 bootstrap 与小样本边界](reports/boptest_prediction_control/results/bootstrap/README.md)
- [全项目结果与来源索引](reports/agent_orchestration/agent_evaluation_report.md)

## Quick Start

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

按复现指南启动 BOPTEST **v0.9.0 / bestest_hydronic_heat_pump** 并准备冻结资产后：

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

### Lightweight Offline Results Reproduction

无需启动 BOPTEST、下载模型或重新训练，仅验证**已保存结果**。独立轻量环境只需 `numpy`、`pandas`、`PyYAML`；可选绘图另需 `matplotlib`：

```bash
python -m pip install numpy pandas PyYAML
bash scripts/reproduce_main_results.sh
# 可选：在新输出目录重建现有预测—控制散点（PNG/SVG）
python -m pip install matplotlib
bash scripts/reproduce_main_results.sh --plot
```

冻结输入合计约 **419 KiB**，不需要下载大型原始预测或检查点才能运行此入口。入口读取 `reports/boptest_prediction_control/results/residual_mlp/` 的闭环比较表、固定计划评分与验收表，以及 `consistency/` 的88行配对记录、参考均值与案例；输入及 SHA256 见[迁移后离线结果清单](configs/benchmark/manifests/offline_results_migrated.json)。复用现有配对和排序函数，核对 **5 类、11 实例、204 回合 = 17 内置参考 + 187 模型回合、1,056 次评分尝试**；同时重算实际有效评分数、可选日期、条件排序一致率及相对同池最优计划的 regret。

每次创建独立的 `.local/offline-results/verified-*/`，输出重算 CSV 和 `verification.json`，**不覆盖冻结数据或以前输出**。可用 `--output <新目录>` 指定位置；缺文件、哈希/格式/身份/计数不一致返回非零状态。图为 **11 实例 × 8 日期 = 88 个模型—日期配对**，展示 day160/292/340 的逐实例均值；这三个日期依天气支持范围选择，非按结果挑选。开环20步末端温度RMSE与12步滚动MPC动作及反馈协议不同，只作描述性对照。预测表没有逐行checkpoint哈希，名称/seed与冻结清单一致不能替代重新验证预测时的加载身份。

### Full BOPTEST Reproduction

轻量入口直接读取已保存配对表中的RMSE，不从逐起点误差重新计算；其原生成链为 `analyze_prediction_control_consistency.py` 读取 `residual_mlp/open_comparison.csv`。上述轻量命令不重新认证全部原始轨迹、共享天气或模型推理。重新采集、训练与真实闭环，以及 `check_boptest_closed_loop.py` / `check_boptest_policy_ranking.py` 的全轨迹验收，仍需各自完整资产；真实仿真另需 Docker、BOPTEST 服务及冻结配置。见[完整复现指南](docs/setup_reproduction.md)。

GitHub Actions 执行静态检查和上述短单元测试；完整服务集成需另行准备 BOPTEST 和冻结资产，再执行 `BOPTEST_INTEGRATION=1 python -m unittest tests.test_benchmark_integration`。

## Repository Structure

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

## Limitations and Reproducibility

- BOPTEST 实验只覆盖一个案例与有限日期，不代表真实楼宇部署；公开观测不包含完整内部状态。
- 时间块隔离与训练支持范围检查不保证联合分布完全一致；不同日期、信息集与成本定义的结果需分别解释。训练种子和重叠窗口不当作新的物理 episode。
- 模型可能产生无效能耗或触发 fallback。限幅、软约束与释放控制是实验机制，不能代替实际设备安全设计。
- 传感器噪声与缺失是仿真 / 客户端观测扰动，不能直接外推为真实硬件故障验证。
- Agent 是受约束的实验编排工具。在 20 条参与开发的用例中，规则流程和本地 LLM 配合固定编排各完成 6/6 条合法请求的仿真与审核；自主选择首个工具的严格评分为 7/20。这不是独立泛化测试，也不是全自主科研系统。见 [Agent 评测](reports/agent_orchestration/agent_eval.md)。
- 本地构建补丁还依赖未分发的外部资产，仅 clone 仓库不能保证重建历史镜像。见[复现指南](docs/setup_reproduction.md)和[产物保存策略](docs/artifact_policy.md)。

## References and License

- [BOPTEST 官方仓库](https://github.com/ibpsa/project1-boptest/tree/v0.9.0)：物理仿真案例与 API，冻结版本见资产清单。
- [UCI Appliances Energy Prediction](https://doi.org/10.24432/C5VC8G)、[PatchTST](https://github.com/yuqinie98/PatchTST)、[TimesFM](https://github.com/google-research/timesfm)：历史预测对照及数据来源。
- [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct)、PyTorch、MLflow、LangGraph：本地 Agent 与实验工程依赖。

**项目代码许可证待所有者确认，当前未授予全仓 MIT 许可。** 第三方代码、构建文件、数据和权重分别适用其上游条款，不因仓库公开而自动获得统一授权。来源、已核对范围与待确认事项见[第三方来源与许可说明](docs/third_party.md)。
