# Terminal-Bench

## 简介

Terminal-Bench 是一个命令行基准测试套件，用于评估 AI 代理在真实世界的多步骤终端任务上的表现。这些任务涵盖了从编译和调试到系统管理的广泛范围，所有任务都在隔离的容器中执行。每个任务都经过严格验证并自动评分（0/1），旨在推动前沿模型证明它们不仅能回答问题，还能采取行动。

EvalScope 支持五个版本：

- **`terminal_bench_v2`**：原始 89 个任务的基准测试（Terminal-Bench 2.0）。
- **`terminal_bench_v2_1`**：改进版本，修复了 26 个任务的 bug、超时问题和防奖励作弊机制（Terminal-Bench 2.1，推荐使用）。
- **`terminal_bench_v4`**：Terminal-Bench 4.0，固定上游版本 **4.0.0**，包含 66 个任务，全部使用独立 verifier 环境。结果不能与 2.0／2.1 直接比较。
- **`terminal_bench_v4_1`**：Terminal-Bench 4.1，固定上游版本 **4.1.0**，任务集与 4.0 相同（66 题），verifier 加固；任务定义从 ModelScope 读取，不再依赖 Harbor Hub。
- **`terminal_bench_science_v0_1`**：Terminal-Bench-Science 0.1，固定至 Harbor Hub 发布版本 **0.1.0**，包含五个科学领域的 70 个纯 CPU 科研任务，全部使用独立 verifier 环境。

相关链接：

- 项目地址：[harbor](https://github.com/harbor-framework/harbor)
- 数据集（Hub）：[terminal-bench-2](https://hub.harborframework.com/datasets/terminal-bench/terminal-bench-2/latest) | [terminal-bench-2-1](https://hub.harborframework.com/datasets/terminal-bench/terminal-bench-2-1/latest) | [terminal-bench 4.0](https://hub.harborframework.com/datasets/terminal-bench/terminal-bench/4) | [terminal-bench-science 0.1.0](https://hub.harborframework.com/datasets/terminal-bench-science/terminal-bench-science/0.1.0)
- 数据集（ModelScope，4.1）：[evalscope/terminal-bench](https://modelscope.cn/datasets/evalscope/terminal-bench)（分支 `v4.1.0`）

## 环境要求

```{important}
- **Python 版本**：必须使用 **Python >= 3.12**。
- **Harbor 版本**：2.0／2.1／4.0 要求 **Harbor >= 0.14.0, < 1.0.0**；4.1 与 Science 0.1 要求 **Harbor >= 0.28.0, < 1.0.0**。旧版本无法处理 4.0 的 sidecar artifact 和 verifier 收集钩子，4.1 与 Science 0.1 还需要更新的 provider 选项。
- **Docker 环境**：默认使用 Docker 运行评测，请确保运行 EvalScope 的环境中已安装并启动 Docker Engine、Docker Compose 以及 `docker` 命令行工具。
- **网络连接**：
  - 2.0／2.1／4.0 与 Science 0.1 从 Harbor Hub 下载数据集，4.1 从 ModelScope 下载，请确保网络通畅。
  - 容器构建和运行时可能需要联网下载依赖，需保证环境网络稳定。
- **模型要求**：仅 `terminus-2` 代理会使用你配置的模型进行推理。其他代理（claude-code、codex 等）是独立的 CLI 工具，使用各自的 API key。
```

## 安装依赖

```bash
pip install --upgrade 'evalscope[terminal_bench]'
```

## 使用方法

请先将 DashScope API 密钥保存到环境变量 `DASHSCOPE_API_KEY`。以下示例会调用模型服务，可能产生费用。

### Terminal-Bench 4.1

任务定义以官方预构建形态镜像到 ModelScope（`evalscope/terminal-bench`，分支 `v4.1.0`）：环境、verifier 和 Compose
sidecar 都引用 digest 固定的 Docker Hub 镜像，因此无需本地构建镜像。EvalScope 会下载快照，并把其中的 `tasks`
目录交给 Harbor 的本地路径数据集加载器。任务集与 4.0 相同（66 题），其中 11 个包含 Docker Compose 服务，3 个要求 H100 GPU。

```python
import os
from evalscope import TaskConfig, run_task

run_task(TaskConfig(
    model='qwen3-coder-plus',
    api_url='https://dashscope.aliyuncs.com/compatible-mode/v1',
    api_key=os.getenv('DASHSCOPE_API_KEY'),
    eval_type='openai_api',
    datasets=['terminal_bench_v4_1'],
    dataset_args={
        'terminal_bench_v4_1': {
            'extra_params': {
                'task_names': ['bun-sourcemap-leak'],
            },
        },
    },
    eval_batch_size=1,
))
```

任务过滤匹配的是快照中的任务目录名，因此请使用 `bun-sourcemap-leak` 或 `ctr-*` 这类写法，而不是带 `terminal-bench/`
前缀的 Hub 名称。只跑 CPU 子集时使用 `exclude_task_names`，例如
`['fp8-rmsnorm-gemm', 'jax-speedrun-gpu', 'math-eval-grader']`。

使用 `e2b` 时，Harbor 会将单容器任务的固定镜像导入为模板，并在沙箱内通过 Docker Compose 运行多容器任务。
请省略 `environment_kwargs.kwargs.prebuilt_template_id`。EvalScope 在 4.1 拒绝此选项，因为 Harbor 可能把 agent 的模板
用于独立 verifier，替换任务指定的官方验证镜像。在 E2B 上运行时请排除 GPU 任务。

### Terminal-Bench 4.0

默认加载 **4.0.0** 的全部 **66 个任务**，使用 Docker 和 `terminus-2`，继承官方任务的资源和时限（agent 为 8 小时），并采用 Harbor 默认回合上限（`max_turns=None`）。所有任务都有独立 verifier，其中 11 个包含 Docker Compose 服务，3 个要求 H100 GPU。全量运行需要支持 H100 的 Linux Docker 主机、足够的多容器资源，以及依赖下载所需的网络连接。

本地 CPU 调试应显式选取任务；`limit` 只限制数量，不能保证排除 GPU 或多容器任务：

```python
import os
from evalscope import TaskConfig, run_task

run_task(TaskConfig(
    model='qwen3-coder-plus',
    api_url='https://dashscope.aliyuncs.com/compatible-mode/v1',
    api_key=os.getenv('DASHSCOPE_API_KEY'),
    eval_type='openai_api',
    datasets=['terminal_bench_v4'],
    dataset_args={
        'terminal_bench_v4': {
            'extra_params': {
                'task_names': ['terminal-bench/bun-sourcemap-leak'],
            },
        },
    },
    eval_batch_size=1,
))
```

`task_names` 支持 Harbor 任务全名或 glob，例如 `terminal-bench/ctr-*`。筛选在 EvalScope 的 shuffle、limit、repeats 和索引之前执行。去掉 `task_names` 即加载全部 66 个任务。在 `TaskConfig` 设置 `repeats=5` 可让每个任务独立运行五次，报告聚合有效 reward 的平均值。子集结果仅用于调试，不代表完整基准分数。

使用 Modal 时，安装额外依赖并配置账号凭据：

```bash
pip install --upgrade 'harbor[modal]>=0.14.0,<1.0.0'
modal token new
```

然后在 `extra_params` 中设置 `'environment_type': 'modal'`。Harbor 根据任务配置选择 GPU，并管理独立 verifier 和 Compose 服务；账号需要能够申请这些资源。

要在同一模型上切换 Agent，请看[单题示例](../user_guides/agent/execution.md)。设置 `agent_config='codex'`、`'claude-code'`、`'dsh'` 或 `'terminus-2'`，用 `sandbox` 选择 Docker 或 E2B。Harbor 负责准备题目环境和执行官方测试。前三种 CLI 默认由 EvalScope 在题目环境中运行。
使用 `eval_type='mock_llm'` 可避免创建不会用到的 EvalScope API 客户端；将 `model` 设置为所选 CLI 支持的模型，并在启动 EvalScope 前配置该工具的凭据。模型名称仍会传给 Harbor，但 `api_url` 和 `api_key` 不会配置外部 CLI。

### Terminal-Bench 2.0 / 2.1

下面用 Docker 和 `terminus-2` 逐个运行 5 个 Terminal-Bench 2.1 任务，检查模型能否在容器中完成任务并获得评分。每个任务沿用默认的资源和超时设置。

```python
import os
from evalscope import TaskConfig, run_task

task_cfg = TaskConfig(
    model='qwen3-coder-plus',
    api_url='https://dashscope.aliyuncs.com/compatible-mode/v1',
    api_key=os.getenv('DASHSCOPE_API_KEY'),
    eval_type='openai_api',
    datasets=['terminal_bench_v2_1'],
    eval_batch_size=1,
    limit=5,
)
run_task(task_cfg)
```

要评测 2.0，将 `terminal_bench_v2_1` 换成 `terminal_bench_v2`。要运行所选版本的全部任务，去掉 `limit=5`。

### Terminal-Bench-Science 0.1

`terminal_bench_science_v0_1` 从 Harbor Hub 固定版本 **0.1.0**（`terminal-bench-science/terminal-bench-science`）加载全部
**70 个纯 CPU 科研工作流任务**，覆盖生命科学、物理科学、数学科学、工程科学与地球科学五个领域。要求
**Harbor >= 0.28.0, < 1.0.0**，默认使用 Docker 和 `terminus-2`，继承上游任务时限（agent 为 8 小时）并采用
Harbor 默认回合上限（`max_turns=None`）。

全部 70 个任务均使用独立 verifier 环境，且通过任务 Dockerfile 或 Compose 定义构建而非预构建镜像：

- **Compose**：其中 5 个任务包含 Docker Compose 多容器服务（Docker 宿主需支持 Docker Compose；在 E2B 上 Harbor 会为 agent
  沙箱自动启用沙箱内 Docker-in-Docker，但该自动检测不会覆盖单独构建的 verifier 环境）。
- **算力与存储限制**：0 个 GPU 任务，1–4 个 CPU，2–16 GB 内存，以及 **2–50 GB 存储空间**（中位数 **10 GB**，最大为
  `terminal-bench-science/onsager-ising-lean` 的 **50 GB**）。在磁盘容量受限的主机或云沙箱上，可使用 `exclude_task_names`
  排除高存储任务。

使用 Docker 和 `terminus-2` 进行单任务冒烟测试：

```python
import os
from evalscope import TaskConfig, run_task

run_task(TaskConfig(
    model='qwen3-coder-plus',
    api_url='https://dashscope.aliyuncs.com/compatible-mode/v1',
    api_key=os.getenv('DASHSCOPE_API_KEY'),
    eval_type='openai_api',
    datasets=['terminal_bench_science_v0_1'],
    dataset_args={
        'terminal_bench_science_v0_1': {
            'extra_params': {
                'task_names': ['terminal-bench-science/symbolic-regression'],
            },
        },
    },
    eval_batch_size=1,
))
```

如需在不调用模型 API 的情况下验证容器构建与独立 verifier，可在 `extra_params` 中设置 `'agent_name': 'oracle'`，并配合
`eval_type='mock_llm'`。

`task_names` 和 `exclude_task_names` 均匹配 Harbor Hub 任务全名（`terminal-bench-science/<slug>`）或 glob 模式。例如，在低存储主机上排除 50 GB 任务：

```python
dataset_args = {
    'terminal_bench_science_v0_1': {
        'extra_params': {
            'exclude_task_names': ['terminal-bench-science/onsager-ising-lean'],
        },
    },
}
```

使用 `e2b` 时，请保持 `environment_kwargs.kwargs.prebuilt_template_id` 未设置。与 4.1 相同，EvalScope 在 Science 0.1
拒绝此选项，防止 Harbor 将 agent 模板复用于独立 verifier 而替换官方验证环境。

此外，E2B 默认的 Dockerfile 解析器不支持包含多个 `FROM` 阶段的多阶段构建（0.1.0 版本中有 6 个 agent 构建和 3 个独立
verifier 构建包含多阶段 `FROM`，例如 agent 侧的 `terminal-bench-science/ont-tn-qc` 和 verifier 侧的
`terminal-bench-science/masked-spherical-remap`；agent 侧的 Compose 自动检测也不会覆盖单独构建的 verifier）。对这些任务请设置
`environment_kwargs={'kwargs': {'docker_host': True}}`，让 agent 与独立 verifier 都在 E2B 沙箱内通过 Docker 构建，或使用
`exclude_task_names` 排除它们：

```python
dataset_args = {
    'terminal_bench_science_v0_1': {
        'extra_params': {
            'environment_type': 'e2b',
            'environment_kwargs': {'kwargs': {'docker_host': True}},
            # 或者不开启 docker_host，改用 exclude_task_names 排除多阶段构建任务，例如：
            # 'exclude_task_names': [
            #     'terminal-bench-science/ont-tn-qc',
            #     'terminal-bench-science/masked-spherical-remap',
            # ],
        },
    },
}
```

## 参数说明

如需调整运行环境或超时，在 `dataset_args` 中为所选版本设置 `extra_params`。例如，使用 2.1 时，可在上面的 `TaskConfig` 中加入 `dataset_args={'terminal_bench_v2_1': {'extra_params': {'max_turns': 100}}}`，将每个任务的交互上限设为 100 轮。

- `environment_type` (str)：运行基准测试的环境类型。默认为 `docker`。支持 `docker`、`daytona`、`e2b`、`modal`。
- `agent_name`（旧配置）选择 Harbor 自带的 Agent，默认 `terminus-2`。使用 Harbor 自带的 CLI 时按其要求配置凭据。新任务可用 `agent_config='harbor:codex'` 显式选择 Harbor 实现，避免同时设置两处。
- `timeout_multiplier` (float)：超时倍率。默认为 1.0。
- `agent_timeout_sec` / `verifier_timeout_sec` (float)：阶段最终超时秒数，不会再被 `timeout_multiplier` 二次放大。
- `agent_timeout_multiplier` / `verifier_timeout_multiplier` (float)：覆盖全局倍率的阶段倍率；不得与同阶段绝对超时同时设置。
- `max_turns` (int 或 None)：最大交互轮数。2.0／2.1 默认为 200，4.0／4.1 与 Science 0.1 默认为 None（采用 Harbor 默认值）。
- `task_names` (list，4.0／4.1／Science 0.1)：可选的任务名或 glob，默认为 None，即加载全部任务。4.0 匹配 Harbor Hub 名称（`terminal-bench/<slug>`），4.1 匹配快照中的任务目录名（`<slug>`），Science 0.1 匹配 Harbor Hub 名称（`terminal-bench-science/<slug>`）。
- `exclude_task_names` (list，4.1／Science 0.1)：可选的任务名或 glob，用于排除任务（例如 4.1 的 GPU 任务 `<slug>` 或 Science 0.1 的高存储任务 `terminal-bench-science/<slug>`）。
- `environment_kwargs` (dict)：传递给 Harbor `EnvironmentConfig` 的额外参数，用于配置容器资源限制等。支持的 key 包括：`override_cpus`、`override_memory_mb`、`override_storage_mb`、`override_gpus`、`force_build`、`delete`、`env` 等。E2B 的 `docker_host` 等 provider 选项放在 `kwargs` 下，需要 Harbor >= 0.28.0。

`override_storage_mb` 是否生效取决于 Docker storage driver 和宿主文件系统是否支持容器配额。容器构建和 verifier
脚本可能需要从网络安装依赖；请通过 `environment_kwargs.env` 注入已批准的镜像或代理。EvalScope 不会根据 verifier
输出推断基础设施故障：verifier 正常写出的 reward `0` 仍按模型失败计分。

## 结果示例

使用 `terminal_bench_v2_1` 时，终端报告中的数据集名称为 `Terminal-Bench-2.1`。假设上例的 5 个任务都获得有效评分，其中 1 个通过，结果如下。

| Model | Dataset | Metric | Subset | Num | Correct | Score |
| --- | --- | --- | --- | ---: | ---: | ---: |
| qwen3-coder-plus | Terminal-Bench-2.1 | Accuracy ↑ | test | 5 | 1 | 20% |

`Num` 是计入评分的任务数。验证器返回 0 表示任务未通过，仍计入分母。若任务运行出错或缺少有效评分，请在 `outputs/<时间戳>/trials/` 中检查对应任务的运行记录。汇总报告保存在同次运行的 `reports/` 目录。

## 故障排除

1. **Docker 连接失败**：请检查 Docker Desktop 或 Docker Engine 是否正在运行，且当前用户有权限访问 Docker socket。
2. **Docker CLI 未找到**：如果 EvalScope 在容器内运行，仅挂载 `/var/run/docker.sock` 是不够的，容器内还需要安装 `docker` 命令行工具。
3. **数据集下载失败**：2.0／2.1／4.0 与 Science 0.1 通过 Harbor Hub 下载，4.1 通过 ModelScope 下载，请检查网络连接或配置代理。
4. **Python 版本错误**：如果遇到语法错误或包兼容性问题，请确认使用的是 Python 3.12+。
