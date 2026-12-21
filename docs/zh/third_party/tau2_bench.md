# τ²-bench

## 简介

[τ²-bench](https://github.com/sierra-research/tau2-bench/tree/v0.2.0) 在 [τ-bench](tau_bench.md) 的航空、零售客服任务之外，增加了电信故障排查。Agent 需要在多轮对话中了解用户需求，按业务规则调用工具完成任务。

本页使用 `tau2` v0.2.0。要评测银行客服的知识检索能力，请参照 [τ³-bench](tau3_bench.md) 在另一个 Python 环境中安装 `tau2` v1.0.0，避免替换当前版本。

支持的评测领域：
- airline：航空公司客服
- retail：零售客服
- telecom：电信客服（新增，包含网络/套餐/账单/故障排查等）

## 安装依赖

```bash
pip install evalscope
# 安装 tau2-bench
pip install "git+https://github.com/sierra-research/tau2-bench@v0.2.0"
```

```{important}
- 数据集由 evalscope 自动从 ModelScope 拉取（数据集 ID：evalscope/tau2-bench-data），并自动设置 TAU2_DATA_DIR。
- 仅支持通过 API 服务评测被测模型（建议用 vLLM 等框架将本地模型先以服务形式暴露）。
```

## 使用方法

先设置环境变量 `DASHSCOPE_API_KEY`。示例用 `qwen-plus` 扮演被测 Agent（`model`）和模拟用户（`extra_params.user_model`）。一个任务可能包含多轮对话，双方的 API 调用都可能产生费用。

`limit=5` 对每个领域分别生效。示例选取 3 个领域，最多评测 15 个任务。只想试跑一个任务时，把 `subset_list` 改为 `['airline']`，并设置 `limit=1`。

```python
import os
from evalscope import TaskConfig, run_task

task_cfg = TaskConfig(
    # 被测代理模型（Agent Model）
    model='qwen-plus',
    api_url='https://dashscope.aliyuncs.com/compatible-mode/v1',
    api_key=os.environ['DASHSCOPE_API_KEY'],
    eval_type='openai_api',  # 使用 OpenAI 兼容的服务评测

    datasets=['tau2_bench'],
    dataset_args={
        'tau2_bench': {
            'subset_list': ['airline', 'retail', 'telecom'],  # 支持三个领域
            'extra_params': {
                # 用户模拟模型（User Model），用于驱动对话环境
                'user_model': 'qwen-plus',
                'api_key': os.environ['DASHSCOPE_API_KEY'],
                'api_base': 'https://dashscope.aliyuncs.com/compatible-mode/v1',
                'generation_config': {
                    'temperature': 0.7,
                }
            }
        }
    },

    eval_batch_size=5,  # 评测并发大小
    limit=5,
    generation_config={
        'temperature': 0.6,
    },
)

run_task(task_cfg)
```

提示：
- 若使用 gpt-4.1-2025-04-14 作为用户模拟模型，请设置：
  - `extra_params.user_model='gpt-4.1-2025-04-14'`
  - `extra_params.api_base='https://api.openai.com/v1'`
  - `extra_params.api_key=os.environ['OPENAI_API_KEY']`

## 评测流程

1) 任务初始化：为代理提供领域 API 工具与策略指导  
2) 用户模拟：用户模型按场景产生自然请求  
3) 代理响应：被测模型按工具与策略生成响应  
4) 多轮交互：持续对话直至任务完成或失败  
5) 结果评估：用任务环境返回的奖励判断是否完成任务

## 评估维度

- 是否完成用户目标（任务完成度）
- 是否正确调用必要的 API 工具
- 是否遵循业务策略与约束

## 领域特性

- 航空（Airline）
  - 工具：航班查询、改签、座位、退改等
  - 典型任务：改签、座位升级、行李问题处理
- 零售（Retail）
  - 工具：商品/订单/库存/支付等
  - 典型任务：商品推荐、订单追踪、退换货处理
- 电信（Telecom，新增）
  - 工具：网络诊断、套餐变更、停复机、故障工单等
  - 典型任务：网络连接问题、账单争议、套餐升级与排障

## 结果示例

下表用假设数据说明如何读报告。每个任务执行一次，全部完成评分。

| 领域（Subset） | 计分任务数（Num） | 成功任务数 | Pass^1 |
| --- | ---: | ---: | ---: |
| airline | 5 | 2 | 40% |
| retail | 5 | 3 | 60% |
| telecom | 5 | 4 | 80% |
| OVERALL | 15 | 9 | 60% |

## 指标说明

**Pass^1** 衡量一次尝试完成任务的概率。一次尝试可以包含多轮对话。每个任务只跑一次时，Pass^1 就是成功任务数除以计分任务数。

设置 `repeats=3` 后，EvalScope 先计算每个任务的成功率，再对任务取平均。例如，同一任务第一次失败、后两次成功，该任务的 Pass^1 是 2/3。
