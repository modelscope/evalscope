# LOCA-Bench 256K

## 概述

LOCA-Bench 256K 测试智能体在工具输出导致对话上下文增长时，能否完成现实场景中的多步骤任务。

## 任务描述

- **任务类型**：模拟应用程序中的智能体任务
- **输入**：任务指令及应用程序工具的访问权限
- **输出**：已完成的任务及其交互历史
- **领域**：教育、行政管理、数据分析、金融和商业

## 主要特点

- 使用官方 256K 环境配置和 ReAct 策略，该策略交替进行模型决策和工具调用。
- 官方运行器会创建每个环境，提供其工具，并对最终状态进行评分。

## 评估说明

- 报告展示了官方任务准确率和平均智能体步骤数。
- 安装 `evalscope[sandbox]` 并从 EvalScope 仓库根目录构建 Docker 镜像。该镜像中已安装 [official LOCA CLI](https://github.com/hkust-nlp/LOCA-bench/tree/8b6fac49d9edd92922593e703b74ea255357c3ec)、Node.js 和 MCP 工具。
- 每个任务都在其独立的 ms-enclave 沙箱中运行。请使用可从沙箱访问的 OpenAI 兼容聊天端点，并配置任务范围的凭证。

```bash
docker build -t evalscope-loca-bench:8b6fac4 evalscope/benchmarks/loca_bench_256k
```

若要进行冒烟测试，请设置 `--limit 1` 并添加以下选项。在 Python 中，请在 `TaskConfig.dataset_args` 中传递相同的选项。

```bash
--dataset-args '{"loca_bench_256k":{"subset_list":["CanvasListTestS2LEnv"]}}'
```

## 属性

| 属性 | 值 |
|----------|-------|
| **基准测试名称** | `loca_bench_256k` |
| **数据集ID** | [evalscope/LOCA-Bench-256K](https://modelscope.cn/datasets/evalscope/LOCA-Bench-256K/summary) |
| **论文** | [Paper](https://arxiv.org/abs/2602.07962) |
| **标签** | `Agent` |
| **指标** | `accuracy`, `steps` |
| **默认示例数** | 0-shot |
| **评估划分** | `test` |

## 数据统计

| 指标 | 值 |
|--------|-------|
| 总样本数 | 75 |
| 提示词长度（平均值） | 33.93 字符 |
| 提示词长度（最小/最大值） | 25 / 42 字符 |

**各子集统计：**

| 子集 | 样本数 | 提示词平均值 | 提示词最小值 | 提示词最大值 |
|--------|---------|-------------|------------|------------|
| `CanvasArrangeExamS2LEnv` | 5 | 34 | 33 | 35 |
| `CanvasListTestS2LEnv` | 5 | 31 | 30 | 32 |
| `CourseAssistantS2LEnv` | 5 | 32 | 31 | 33 |
| `ABTestingS2LEnv` | 5 | 26 | 25 | 27 |
| `AcademicWarningS2LEnv` | 5 | 32 | 31 | 33 |
| `ApplyPhDEmailS2LEnv` | 5 | 30 | 29 | 31 |
| `MachineOperatingS2LEnv` | 5 | 33 | 32 | 34 |
| `SetConfCrDdlS2LEnv` | 5 | 29 | 28 | 30 |
| `ExcelMarketResearchS2LEnv` | 5 | 36 | 35 | 37 |
| `FilterLowSellingProductsS2LEnv` | 5 | 41 | 40 | 42 |
| `UpdateMaterialInventoryS2LEnv` | 5 | 40 | 39 | 41 |
| `WoocommerceNewWelcomeS2LEnv` | 5 | 38 | 37 | 39 |
| `WoocommerceStockAlertS2LEnv` | 5 | 38 | 37 | 39 |
| `NhlB2bAnalysisS2LEnv` | 5 | 31 | 30 | 32 |
| `PayableInvoiceCheckerS2LEnv` | 5 | 38 | 37 | 39 |

## 样例示例

**子集**: `CanvasArrangeExamS2LEnv`

```json
{
  "input": [
    {
      "id": "1fe48302",
      "content": "CanvasArrangeExamS2LEnv (seed 42)"
    }
  ],
  "id": 0,
  "group_id": 0,
  "subset_key": "CanvasArrangeExamS2LEnv",
  "metadata": {
    "configuration": {
      "name": "CanvasArrangeExamS2LEnv",
      "env_class": "gem.envs.canvas_arrange_exam_s2l.canvas_arrange_exam_s2l.CanvasArrangeExamS2LEnv",
      "env_params": {
        "seed": 42,
        "num_courses": 160,
        "canvas_exam_rate": 0.8,
        "email_exam_rate": 0.2
      },
      "mcp_servers": {
        "canvas": {
          "enabled": true,
          "type": "canvas",
          "params": {
            "data_dir": "{task_workspace}/local_db/canvas",
            "login_id": "rkelly27@mcp.com",
            "password": "student_password_123"
          }
        },
        "email": {
          "enabled": true,
          "type": "email",
          "params": {
            "data_dir": "{task_workspace}/local_db/emails",
            "email": "rkelly27@mcp.com",
            "password": "ronald_81q2O"
          }
        },
        "excel": {
          "enabled": true,
          "type": "excel",
          "params": {
            "excel_files_path": "{agent_workspace}"
          }
        },
        "filesystem": {
          "enabled": true,
          "type": "filesystem",
          "params": {
            "workspace_path": "{agent_workspace}"
          }
        },
        "python_execute": {
          "enabled": true,
          "type": "python_execute",
          "params": {
            "workspace_dir": "{agent_workspace}"
          }
        },
        "claim_done": {
          "enabled": true,
          "type": "claim_done",
          "params": {}
        },
        "memory": {
          "enabled": true,
          "type": "memory",
          "params": {
            "memory_file_path": "{agent_workspace}/memory/memory.json"
          }
        }
      }
    },
    "seed": 42
  }
}
```

## 提示模板

*未定义提示模板。*

## 额外参数

| 参数 | 类型 | 默认值 | 描述 |
|-----------|------|---------|-------------|
| `max_context_size` | `int` | `262144` | 传递给官方 ReAct runner 的上下文窗口。 |
| `max_tool_uses` | `int` | `500` | 每个 episode 中工具使用的最大次数。 |
| `harness_timeout` | `int` | `3600` | 每个样本 harness 进程的总体超时时间（秒）。 |

## 沙箱配置

此基准测试需要一个用于代码执行的沙箱环境。

```json
{
  "image": "evalscope-loca-bench:8b6fac4",
  "working_dir": "/workspace",
  "tools_config": [
    "shell_executor"
  ]
}
```

## 使用方法

### 使用 CLI

```bash
evalscope eval \
    --model YOUR_MODEL \
    --api-url OPENAI_API_COMPAT_URL \
    --api-key EMPTY_TOKEN \
    --datasets loca_bench_256k \
    --sandbox '{"enabled": true}' \
    --limit 10  # 正式评估时请删除此行
```

### 使用 Python

```python
from evalscope import run_task
from evalscope.config import TaskConfig

task_cfg = TaskConfig(
    model='YOUR_MODEL',
    api_url='OPENAI_API_COMPAT_URL',
    api_key='EMPTY_TOKEN',
    datasets=['loca_bench_256k'],
    sandbox={'enabled': True},
    dataset_args={
        'loca_bench_256k': {
            # subset_list: ['CanvasArrangeExamS2LEnv', 'CanvasListTestS2LEnv', 'CourseAssistantS2LEnv']  # 可选，用于评估特定子集
            # extra_params: {}  # 使用默认额外参数
        }
    },
    limit=10,  # 正式评估时请删除此行
)

run_task(task_cfg=task_cfg)
```
