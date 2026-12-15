# Terminal-Bench-4.1


## 概述

Terminal-Bench 4.1 使用官方 Harbor 测试框架，在 66 个具有挑战性的终端任务上评估智能体。它是 Terminal-Bench 4.0 的验证器加固版本：任务集保持不变，但验证器、工件清理和可复现性得到了加强。任务在隔离环境中运行，并由官方验证器进行评分。

## 任务描述

- **任务类型**：命令行智能体评估
- **输入**：任务指令和隔离的运行时环境
- **输出**：智能体生成的工件和任务完成情况，由官方验证器检查
- **领域**：软件工程、机器学习、安全、科学和运维

## 主要特点

- 66 个任务，与 4.0 版本相同；所有 66 个任务定义均针对验证器加固进行了修订
- 任务定义以官方预构建形式镜像到 ModelScope (`evalscope/terminal-bench`, branch `v4.1.0`)，因此环境、验证器和 Compose sidecars 引用了固定摘要（digest-pinned）的 Docker Hub 镜像
- 11 个多容器任务和 3 个需要 H100 GPU 的任务 (`fp8-rmsnorm-gemm`, `jax-speedrun-gpu`, `math-eval-grader`)
- 所有任务均使用独立的验证器环境
- 官方智能体超时时间为每个任务 8 小时；包含特定任务的 CPU、内存和验证器预算

## 评估说明

- 需要 **Python>=3.12**、**Harbor>=0.28.0,<1.0.0** 以及 `pip install 'evalscope[terminal_bench]'`
- 从 ModelScope 加载数据集，并将快照的 `tasks` 目录传递给 Harbor 的本地路径数据集加载器，因此不需要 Harbor Hub 账户
- 分数为有效官方验证器奖励（0/1）的平均值；失败的试验和无效奖励不计入有效分数
- 默认使用 Docker 和 terminus-2；terminus-2 使用配置的 EvalScope 模型，而外部 CLI 智能体使用其自身的 API 凭证
- 使用 E2B 时，Harbor 会为单容器任务导入固定镜像，并在沙箱内为多容器任务运行 Docker Compose。请保持 `environment_kwargs.kwargs.prebuilt_template_id` 未设置，以便独立验证器使用其官方镜像。E2B 要求排除 GPU 任务。
- 完整评估需要一个支持 H100 GPU 访问和多容器支持的 Docker 主机
- 使用 `task_names` / `exclude_task_names` 指定显式子集，使用 `repeats` 进行重复试验；子集结果不可与完整的 4.1 评估结果进行比较
- [使用示例](https://evalscope.readthedocs.io/zh-cn/latest/third_party/terminal_bench.html)


## 属性

| 属性 | 值 |
|----------|-------|
| **基准测试名称** | `terminal_bench_v4_1` |
| **数据集ID** | [evalscope/terminal-bench](https://modelscope.cn/datasets/evalscope/terminal-bench/summary) |
| **论文** | N/A |
| **标签** | `Coding` |
| **指标** | `accuracy` |
| **默认示例数** | 0-shot |
| **评估划分** | `test` |


## 数据统计

| 指标 | 值 |
|--------|-------|
| 总样本数 | 66 |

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
| `agent_name` | `str` | `terminus-2` | 在 Harbor 中使用的智能体类型。只有 terminus-2 使用 evalscope 模型进行推理；其他智能体（如 claude-code, codex 等）作为具有独立 API 密钥的独立 CLI 工具运行。选项：['oracle', 'terminus-2', 'claude-code', 'codex', 'qwen-coder', 'openhands', 'opencode', 'mini-swe-agent'] |
| `timeout_multiplier` | `float` | `1.0` | 超时乘数。如果发生超时错误，考虑增加此值。 |
| `agent_timeout_sec` | `float` | `None` | 最终智能体超时时间（秒）。不能与 agent_timeout_multiplier 结合使用。 |
| `verifier_timeout_sec` | `float` | `None` | 最终验证器超时时间（秒）。不能与 verifier_timeout_multiplier 结合使用。 |
| `agent_timeout_multiplier` | `float` | `None` | 智能体超时乘数。覆盖智能体阶段的 timeout_multiplier。 |
| `verifier_timeout_multiplier` | `float` | `None` | 验证器超时乘数。覆盖验证器阶段的 timeout_multiplier。 |
| `max_turns` | `int` | `None` | 最大智能体轮次。None 表示使用 Harbor 智能体默认值。 |
| `environment_kwargs` | `dict` | `{}` | 传递给 Harbor EnvironmentConfig 的额外 kwargs。支持的键包括：override_cpus, override_memory_mb, override_storage_mb, override_gpus, force_build, delete, env 等。E2B 提供程序选项（如 docker_host）放在 `kwargs` 下。保持 prebuilt_template_id 未设置以保留官方验证器镜像。 |
| `task_names` | `list` | `None` | 可选的任务目录名称或 glob 模式，例如 bun-sourcemap-leak 或 ctr-*。 |
| `exclude_task_names` | `list` | `None` | 可选的要排除的任务目录名称或 glob 模式，例如仅 CPU 子集中的 GPU 任务。 |

## 使用方法

### 使用 CLI

```bash
evalscope eval \
    --model YOUR_MODEL \
    --api-url OPENAI_API_COMPAT_URL \
    --api-key EMPTY_TOKEN \
    --datasets terminal_bench_v4_1 \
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
    datasets=['terminal_bench_v4_1'],
    dataset_args={
        'terminal_bench_v4_1': {
            # extra_params: {}  # 使用默认额外参数
        }
    },
    limit=10,  # 正式评估时请删除此行
)

run_task(task_cfg=task_cfg)
```
