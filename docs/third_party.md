# 数据、模型与第三方代码来源

## 项目授权状态

**项目自身代码许可证待所有者确认，本仓库当前没有授予全仓 MIT 许可。** 本次审阅可以确认公开文件、依赖引用和部分固定版本许可，无法替作者确认全部代码是否独立创作、是否有共同作者或单位权利、历史权重来源，以及所有第三方再分发义务。

若所有者确认自行编写代码的权属，可再考虑仅对该部分采用 MIT；下列第三方代码、构建文件、数据及模型权重仍分别适用原许可。不要把“依赖采用宽松许可”理解为“整个仓库自动可按 MIT 再授权”。

## 数据、模型与仿真资产

| 资产 | 用途、版本与位置 | 来源、许可与边界 |
| --- | --- | --- |
| Appliances Energy Prediction | time series forecasting 真实楼宇数据；`data/raw/energydata_complete.csv` | [UCI 数据页面](https://archive.ics.uci.edu/dataset/374/appliances+energy+prediction)标注 CC BY 4.0。引用：Candanedo, L. (2017), *Appliances Energy Prediction*, UCI Machine Learning Repository, [DOI:10.24432/C5VC8G](https://doi.org/10.24432/C5VC8G)。来源包含 Reliable Prognosis 天气数据，保留归属说明。 |
| BOPTEST | v0.9.0，commit `9b1610bf7a108826bb3d22c72bffd2d71d7bb0a9`；主案例 `bestest_hydronic_heat_pump` | [上游许可](https://github.com/ibpsa/project1-boptest/blob/v0.9.0/license.md)为修订 BSD 3-Clause 并有 Enhancements 附加段；还列有 BOPTEST-Service、BACpypes、IDEAS 等声明。原文副本见 [BOPTEST-v0.9.0.txt](licenses/BOPTEST-v0.9.0.txt)。源码与 FMU 不在本仓库分发；本地构建补丁保留上游条款。 |
| BOPTEST-Service | `deployment/boptest/local-build.patch` 涉及的服务端构建文件 | Copyright (c) 2022, Alliance for Sustainable Energy, LLC, and other contributors；BSD 条款原文见 [BOPTEST-Service-v0.9.0.txt](licenses/BOPTEST-Service-v0.9.0.txt)。 |
| PatchTST | time series forecasting 官方对照，记录 commit `204c21efe0b39603ad6e2ca640ef5896646ab1a9`；探索入口在 `scripts/legacy/time_series_forecasting/` | 固定 commit 的 [LICENSE](https://github.com/yuqinie98/PatchTST/blob/204c21efe0b39603ad6e2ca640ef5896646ab1a9/LICENSE)为 Apache 2.0。上游源码在未跟踪的 `external/PatchTST/`；本仓库简化实现与历史检查点需分别确认来源，不自动与官方实现或其权重等同。 |
| TimesFM | time series forecasting 零样本对照；`google/timesfm-3.0-pytorch`，缓存 revision 见历史结果 `config.json` | [上游源码](https://github.com/google-research/timesfm)的 Apache 2.0 代码许可与 **3.0 预训练权重许可不同**。上游声明 3.0 下载权重适用 `timesfm-non-commercial-license-v1.0`，限制非商业、非生产用途；使用前核对实际模型 revision 的[模型卡](https://huggingface.co/google/timesfm-3.0-pytorch)。本仓库不分发该预训练权重，不能按源码许可推断权重可商用。 |
| Qwen2.5-1.5B-Instruct | agent orchestration 本地 Agent；固定 revision 与哈希见 `configs/agent/local_model_manifest.json` | [模型卡](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct)标注 Apache 2.0；权重不纳入本仓库。下载和再分发时保留对应版本许可、归属与通知。 |
| MinIO / MinIO Client | 历史 BOPTEST 本地构建；commits `0d7408fc9969caf07de6a8c3a84f9fbb10a6739e` / `b00526b153a31b36767991a4f5ce2cced435ee8e` | 两个记录版本的 [MinIO LICENSE](https://github.com/minio/minio/blob/0d7408fc9969caf07de6a8c3a84f9fbb10a6739e/LICENSE) / [mc LICENSE](https://github.com/minio/mc/blob/b00526b153a31b36767991a4f5ce2cced435ee8e/LICENSE)均为 AGPLv3；原文见 [AGPL-3.0.txt](licenses/AGPL-3.0.txt)。本仓库保存若干上游构建 Dockerfile，见 `deployment/boptest/minio*-Dockerfile*`；这些文件不作为项目原创 MIT 代码。MinIO 源码目录和镜像未纳入本仓库，使用或分发服务/镜像需核对 AGPL 与其他组件义务。 |

thermal control 自建热工数据和 boptest prediction control BOPTEST 采集结果为实验产物；生成方式、信息边界与版本见各研究报告。数据和项目生成权重的独立授权范围仍待所有者确认，不能以其由实验生成而推定不受其他条款影响。

## 主要软件依赖

| 依赖 | 上游许可线索 | 使用方式 |
| --- | --- | --- |
| NumPy、pandas、SciPy、scikit-learn | 各上游 BSD 系列许可 | 数值处理、统计与历史基线；以安装版本的 LICENSE / NOTICE 为准 |
| PyTorch | [BSD-style license](https://github.com/pytorch/pytorch/blob/main/LICENSE)及第三方声明 | 动力学模型、训练与推理；并未将 PyTorch 源码纳入本仓库 |
| PyYAML、Gymnasium | [PyYAML](https://github.com/yaml/pyyaml/blob/main/LICENSE)、[Gymnasium](https://github.com/Farama-Foundation/Gymnasium/blob/main/LICENSE)的 MIT 许可 | 配置解析与仿真接口 |
| MLflow | [Apache 2.0](https://github.com/mlflow/mlflow/blob/master/LICENSE.txt) | 可选实验追踪 |
| LangGraph、Transformers、Accelerate | 各上游 [LangGraph](https://github.com/langchain-ai/langgraph)、[Transformers](https://github.com/huggingface/transformers)、[Accelerate](https://github.com/huggingface/accelerate)许可 | 受约束 Agent 编排与本地模型运行；具体附属包按版本独立核对 |

固定依赖见 `pyproject.toml`、`deployment/benchmark/requirements.lock`、`deployment/agent/requirements.lock`。此表是主要依赖索引，不是所有传递依赖的完整许可证清单；发布二进制或镜像前须按实际构建生成并审阅相应清单。

## 本轮审阅与待确认事项

2026-12-10 基于公开 `main` 的文件和固定上游许可审阅：保留实验结果和历史提交，补齐 BOPTEST / Service 与 MinIO 许可原文，补充 TimesFM 代码与权重的许可差异；没有重新授权第三方内容。

仍需所有者确认：自行编写代码的完整权属；简化 PatchTST、Industrial Benchmark 适配及历史模型文件的来源与再分发范围；生成数据和检查点是否单独授权；镜像内 MinIO、Modelica/FMU 组件与安装包的分发条件。未完成这些确认前不添加根目录 MIT `LICENSE`，也不声明已经完成全仓法律合规认证。
