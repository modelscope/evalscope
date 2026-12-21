# Terminal-Bench-Science-0.1


## 概述

Terminal-Bench-Science 0.1 使用官方 Harbor 框架在五个科学领域的 70 个科研工作流任务上评估智能体。

## 任务描述

- **任务类型**：命令行智能体评估
- **输入**：科研任务指令、数据集以及隔离的容器环境
- **输出**：由官方独立验证器检查的研究产物和任务完成情况
- **领域**：生命科学、物理科学、数学科学、工程科学与地球科学

## 主要特点

- 固定至 Harbor Hub 发布版本 **0.1.0**，采用内容寻址的任务版本。
- 70 个纯 CPU 任务（0 个 GPU 任务），全部使用独立验证器环境，其中包含 5 个 Docker Compose 多容器任务。
- 任务预算继承上游配置（8 小时智能体超时、1–4 个 CPU、2–16 GB 内存、2–50 GB 存储空间，中位数 10 GB，最大 50 GB 出现在 `terminal-bench-science/onsager-ising-lean`）。

## 评估说明

- 准确率是有效官方验证器奖励（0 或 1）的平均值；失败的试验和无效奖励作为错误排除，不计入有效分数。
- 需要 Python 3.12+，Harbor 0.28.0 至低于 1.0.0 的版本，以及 `pip install 'evalscope[terminal_bench]'`。
  默认设置使用 Docker 和 terminus-2。
- 任务从 Dockerfile／Compose 定义构建而非预构建镜像；在 E2B 上请保持 `environment_kwargs.kwargs.prebuilt_template_id` 未设置，以便 Harbor 保留独立验证器环境。
- 使用 `task_names` 或 `exclude_task_names` 配合 Harbor Hub 任务名（例如 `terminal-bench-science/symbolic-regression` 或 `terminal-bench-science/onsager-ising-lean`）运行子集或在低存储主机上排除高存储任务。
- [设置和使用方法](https://evalscope.readthedocs.io/zh-cn/latest/third_party/terminal_bench.html)


## 属性

| 属性 | 值 |
|----------|-------|
| **基准测试名称** | `terminal_bench_science_v0_1` |
| **数据集ID** | [0.1.0](https://hub.harborframework.com/datasets/terminal-bench-science/terminal-bench-science/0.1.0) |
| **论文** | N/A |
| **标签** | `Coding` |
| **指标** | `accuracy` |
| **默认示例数** | 0-shot |
| **评估划分** | `test` |


## 数据统计

| 指标 | 值 |
|--------|-------|
| 总样本数 | 70 |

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
| `environment_type` | `str` | `docker` | 运行基准测试的环境类型。选项：['docker', 'daytona', 'e2b', 'modal'] |
| `agent_name` | `str` | `terminus-2` | 在 Harbor 中使用的智能体类型。只有 terminus-2 使用 evalscope 模型进行推理；其他智能体（如 claude-code, codex 等）作为独立的 CLI 工具运行，并使用自己的 API 密钥。选项：['oracle', 'terminus-2', 'claude-code', 'codex', 'qwen-coder', 'openhands', 'opencode', 'mini-swe-agent'] |
| `timeout_multiplier` | `float` | `1.0` | 超时乘数。如果发生超时错误，请考虑增加此值。 |
| `agent_timeout_sec` | `float` | `None` | 最终智能体超时时间（秒）。不能与 agent_timeout_multiplier 结合使用。 |
| `verifier_timeout_sec` | `float` | `None` | 最终验证器超时时间（秒）。不能与 verifier_timeout_multiplier 结合使用。 |
| `agent_timeout_multiplier` | `float` | `None` | 智能体超时乘数。覆盖智能体阶段的 timeout_multiplier。 |
| `verifier_timeout_multiplier` | `float` | `None` | 验证器超时乘数。覆盖验证器阶段的 timeout_multiplier。 |
| `max_turns` | `int` | `None` | 最大智能体轮次。None 表示使用 Harbor 智能体的默认值。 |
| `environment_kwargs` | `dict` | `{}` | 传递给 Harbor EnvironmentConfig 的额外 kwargs。支持的键：override_cpus, override_memory_mb, override_storage_mb, override_gpus, force_build, delete, env 等。E2B 提供程序选项（如 docker_host）放在 `kwargs` 下。保持 prebuilt_template_id 未设置以保留官方验证器镜像。 |
| `task_names` | `list` | `None` | 可选的 Harbor 任务名称或 glob 模式，例如 terminal-bench-science/symbolic-regression 或 terminal-bench-science/inverse-*。 |
| `exclude_task_names` | `list` | `None` | 可选的要排除的 Harbor 任务名称或 glob 模式，例如在低存储环境中排除 terminal-bench-science/onsager-ising-lean。 |

## 使用方法

### 使用 CLI

```bash
evalscope eval \
    --model YOUR_MODEL \
    --api-url OPENAI_API_COMPAT_URL \
    --api-key EMPTY_TOKEN \
    --datasets terminal_bench_science_v0_1 \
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
    datasets=['terminal_bench_science_v0_1'],
    dataset_args={
        'terminal_bench_science_v0_1': {
            # extra_params: {}  # 使用默认额外参数
        }
    },
    limit=10,  # 正式评估时请删除此行
)

run_task(task_cfg=task_cfg)
```
