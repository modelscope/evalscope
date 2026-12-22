# OSWorld 2.1


## 概述

OSWorld 2.1 测试视觉模型在 Ubuntu 桌面上完成多步骤任务的能力。

## 任务描述

- **任务类型**：桌面控制
- **输入**：任务描述和屏幕截图
- **输出**：每轮一个工具调用，用于控制桌面或询问模拟用户
- **领域**：文件管理、电子表格、图像编辑和网络研究

## 主要特点

- 从共享的 OSWorld-Verified E2B 模板上的五个桌面任务开始。无需本地 Docker 或镜像构建。
- 官方包含 82 个任务的 `offline` 和 108 个任务的 `all` 列表可用于单独配置的环境。
- 每次尝试都从一个全新的桌面开始。设置 `task_ids` 以选择任务，并设置 `agent_config.max_steps` 以更改每个阶段的 50 轮限制。

## 评估说明

- 官方任务评估器检查最终桌面状态并授予 0–1 分。报告计算有效奖励的平均值。
- 报告子集、步数预算和有效任务数量。仅使用共享模板无法运行全部 108 个任务。
- 即使在离线列表中，某些任务也需要额外的应用程序、磁盘空间、模拟器、评判器或自托管网站。
- 安装 `e2b>=2.63.0` 并使用支持函数调用的视觉模型。为官方评估器允许一个 E2B 沙箱，并为每个活动桌面允许一个沙箱。
- 请求访问两个 ModelScope 数据集并登录。[设置指南](../third_party/osworld_v2_1.md)。


## 属性

| 属性 | 值 |
|----------|-------|
| **基准测试名称** | `osworld_v2_1` |
| **数据集ID** | [evalscope/osworld_v2_tasks](https://modelscope.cn/datasets/evalscope/osworld_v2_tasks/summary) |
| **论文** | N/A |
| **标签** | `Agent`, `FunctionCalling`, `MultiModal`, `MultiTurn` |
| **指标** | `reward` |
| **默认示例数** | 0-shot |
| **评估划分** | `test` |


## 数据统计

| 指标 | 值 |
|--------|-------|
| 总样本数 | 5 |
| 提示词长度（平均值） | 549 字符 |
| 提示词长度（最小/最大值） | 234 / 776 字符 |

## 样例示例

*无可用样例示例。*

## 提示模板

**提示模板：**
```text
{question}
```

## 额外参数

| 参数 | 类型 | 默认值 | 描述 |
|-----------|------|---------|-------------|
| `task_ids` | `list` | `None` | 所选子集中的三位数字任务 ID。 |

## 使用方法

### 使用 CLI

```bash
evalscope eval \
    --model YOUR_MODEL \
    --api-url OPENAI_API_COMPAT_URL \
    --api-key EMPTY_TOKEN \
    --datasets osworld_v2_1 \
    --agent-config '{"mode":"native","strategy":"function_calling","max_steps":50}' \
    --limit 10  # 正式评估时请删除此行
```

### 使用 Python

```python
from evalscope import TaskConfig, run_task
from evalscope.api.agent import NativeAgentConfig

task_cfg = TaskConfig(
    model='YOUR_MODEL',
    api_url='OPENAI_API_COMPAT_URL',
    api_key='EMPTY_TOKEN',
    datasets=['osworld_v2_1'],
    agent_config=NativeAgentConfig(
        strategy='function_calling',
        max_steps=50,
    ),
    dataset_args={
        'osworld_v2_1': {
            # extra_params: {}  # 使用默认额外参数
        }
    },
    limit=10,  # 正式评估时请删除此行
)

run_task(task_cfg=task_cfg)
```
