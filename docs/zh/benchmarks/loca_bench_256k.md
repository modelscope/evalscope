# LOCA-Bench 256K

## 概述

LOCA-Bench 评估在模拟应用程序中工作的智能体，随着工具结果扩展对话上下文。
此适配器针对 256K 配置运行官方 ReAct 框架。

## 任务描述

- **任务类型**：模拟工作场所中的多步智能体任务
- **输入**：一个带种子（seeded）的环境、其任务指令以及其模拟的 MCP 工具
- **输出**：任务完成状态以及模型与工具消息的轨迹
- **领域**：模拟行政管理、数据分析、金融及商业工作流程

## 主要特点

- ModelScope `test` 拆分包含 15 个任务族中全部 75 个官方 256K 配置。
- [固定的官方测试框架](https://github.com/hkust-nlp/LOCA-bench/tree/8b6fac49d9edd92922593e703b74ea255357c3ec)
  用于创建环境并评估其最终状态。

## 评估说明

- 在隔离运行时中，使用固定版本的官方 CLI 的可信启动器的 argv 配置 `extra_params.harness_launcher`。该启动器接收 `loca run` 参数，并需要访问每个样本的工作目录以及作用域限定的 OpenAI 兼容模型端点。保持 harness 及其 Python 和终端工具与主机文件、凭据和网络服务隔离。使用任务范围的模型凭据。在禁用出站网络访问之前，预安装 harness 依赖项和任何 MCP 服务器包。
- 对于冒烟测试运行，将示例中的 API URL 和密钥替换为作用域限定的中继，设置 `--limit 1`，并添加以下选项。在 Python 中，在 `TaskConfig.dataset_args` 中传递相同的子集和启动器。

```bash
--dataset-args '{"loca_bench_256k":{"subset_list":["CanvasListTestS2LEnv"],"extra_params":{"harness_launcher":["/path/to/isolated-loca"],"max_tool_uses":8}}}'
```
- `extra_params.max_context_size` 默认为 262,144 个 token。根据模型的上下文窗口调整此值，并为长工具结果预留内存和时间。适配器运行官方的 ReAct 策略。
- 报告使用官方的每任务准确率和 agent 步骤的平均数量。运行时和评分错误会显示为评估错误。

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

| 指标 | 数值 |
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
      "id": "fcf4d6bb",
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
| `harness_launcher` | `list` | `[]` | 受信任的、隔离的官方 LOCA CLI 启动器的参数向量。 |
| `max_context_size` | `int` | `262144` | 传递给官方 ReAct 运行器的上下文窗口。 |
| `max_tool_uses` | `int` | `500` | 每个回合中工具使用的最大次数。 |
| `harness_timeout` | `int` | `3600` | 每个样本测试框架进程的总体超时时间（秒）。 |

## 使用方法

### 使用 CLI

```bash
evalscope eval \
    --model YOUR_MODEL \
    --api-url OPENAI_API_COMPAT_URL \
    --api-key EMPTY_TOKEN \
    --datasets loca_bench_256k \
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
