# τ-bench

## 简介

[τ-bench](https://github.com/sierra-research/tau-bench) 用多轮客服对话测试 Agent 能否按业务规则办完用户委托的事。例如，用户要改签机票，Agent 需要问清需求、查询航班，再调用工具修改预订。另一个模型扮演用户，根据 Agent 的回复继续对话。

支持的评测领域：
- `airline`：航空公司客服场景
- `retail`：零售客服场景

## 安装依赖

在运行评测之前需要安装以下依赖：

```bash
pip install evalscope  # 安装 evalscope
pip install git+https://github.com/sierra-research/tau-bench  # 安装 tau-bench
```

## 使用方法

被测模型需要提供兼容 OpenAI 的 API。要使用本地模型，请先用 vLLM 等工具启动服务。

先设置环境变量 `DASHSCOPE_API_KEY`。示例用 `qwen-plus` 扮演被测 Agent（`model`）和模拟用户（`extra_params.user_model`）。一个任务可能包含多轮对话，双方的 API 调用都可能产生费用。

`limit=5` 对每个领域分别生效。示例选取 2 个领域，最多评测 10 个任务。只想试跑一个任务时，把 `subset_list` 改为 `['airline']`，并设置 `limit=1`。

```python
import os
from evalscope import TaskConfig, run_task

task_cfg = TaskConfig(
    model='qwen-plus',
    api_url='https://dashscope.aliyuncs.com/compatible-mode/v1',
    api_key=os.environ['DASHSCOPE_API_KEY'],
    eval_type='openai_api',  # 使用API模型服务
    datasets=['tau_bench'],
    dataset_args={
        'tau_bench': {
            'subset_list': ['airline', 'retail'],  # 选择评测领域
            'extra_params': {
                'user_model': 'qwen-plus',  # 用户模拟模型
                'api_key': os.environ['DASHSCOPE_API_KEY'],
                'api_base': 'https://dashscope.aliyuncs.com/compatible-mode/v1',
                'generation_config': {
                    'temperature': 0.7,
                    'max_tokens': 1024
                }
            }
        }
    },
    eval_batch_size=5,
    limit=5,
    generation_config={
        'temperature': 0.6,
        'max_tokens': 4096,
    },
)

run_task(task_cfg=task_cfg)
```


## 评测方法说明

### 对话流程

τ-bench 的评测流程包含以下关键步骤：

1. **任务初始化**：系统为代理提供特定领域的API工具集和策略指导
2. **用户模拟**：用户模拟器根据预定义场景生成自然的用户请求
3. **代理响应**：被测试的代理模型根据工具和策略生成响应
4. **多轮交互**：用户和代理进行多轮对话直到任务完成或失败
5. **结果评估**：用任务环境返回的奖励判断是否完成任务

### 评估维度

- 代理是否成功完成用户请求的核心任务
- 是否正确使用了必要的API工具

### 领域特性

#### 航空公司场景 (Airline)
- **API工具**：航班查询、预订修改、座位选择、退改签等
- **策略要求**：费用透明、客户优先级、安全规定遵循
- **典型任务**：航班改签、座位升级、行李问题处理

#### 零售场景 (Retail)
- **API工具**：商品查询、订单管理、库存检查、支付处理等
- **策略要求**：价格准确、库存实时性、客户满意度
- **典型任务**：商品推荐、订单跟踪、退换货处理

## 结果分析

### 输出示例

下表用假设数据说明如何读报告。每个任务执行一次，全部完成评分。

| 领域（Subset） | 计分任务数（Num） | 成功任务数 | Pass^1 |
| --- | ---: | ---: | ---: |
| airline | 5 | 2 | 40% |
| retail | 5 | 3 | 60% |
| OVERALL | 10 | 5 | 50% |

### 性能分析指标

**Pass^1** 衡量一次尝试完成任务的概率。一次尝试可以包含多轮对话。每个任务只跑一次时，Pass^1 就是成功任务数除以计分任务数。

设置 `repeats=3` 后，EvalScope 先计算每个任务的成功率，再对任务取平均。例如，同一任务第一次失败、后两次成功，该任务的 Pass^1 是 2/3。
