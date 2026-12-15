# SWE-bench_Pro

## 简介

[SWE-bench_Pro](https://github.com/scaleapi/SWE-bench_Pro-os) 是 Scale AI 在 SWE-bench 之上构建的更具挑战性的基准测试，用于评估大语言模型（LLM）/Agent 在**长周期、多语言、真实代码库**软件工程任务中的能力。给定一个代码库和一个 issue 描述，模型需要在每个实例独立的 Docker 容器中通过多轮 agent 循环自主探索代码、编辑源文件并提交可通过隐藏单元测试的补丁。

需要评估跨语言项目上的多轮修复能力时，可选择 Pro。复现已有 Verified 或 Lite 成绩时，请使用[对应的 SWE-bench 数据集](swe_bench.md)。两者任务和评分环境不同。

## 任务描述

- **任务类型**：自动化软件工程 / 缺陷修复（Agentic）
- **输入**：GitHub issue 描述（`problem_statement`）
- **输出**：经过自主编辑后收集到的代码补丁（unified diff 格式）
- **编程语言**：多语言（`repo_language` 字段；如 JavaScript/TypeScript、Python、Go 等）

## 关键特性

模型在每题独立的容器内编辑仓库。补丁需要修复指定的失败测试，并让指定的原有测试继续通过。Docker 镜像按需下载，无需本地构建。

## 安装依赖

SWE-bench_Pro 依赖 Docker 来保证评测可复现。

1. **安装 Docker**：参考 [Docker 安装指南](https://docs.docker.com/engine/install/)
2. **Linux 用户额外配置**：建议执行 [Linux 安装后步骤](https://docs.docker.com/engine/install/linux-postinstall/) 以避免每次都需要 `sudo`
3. 安装 Python 依赖：

```bash
pip install 'evalscope[sandbox]'
```

`evalscope[sandbox]` 会安装 [`ms-enclave`](https://pypi.org/project/ms-enclave/) 与 docker SDK。

```{note}
首次运行时会自动从 DockerHub 拉取每个实例的镜像（每个镜像约 1–4 GB），并自动克隆 `scaleapi/SWE-bench_Pro-os` 仓库至 `~/.cache/evalscope/swe_bench_pro/SWE-bench_Pro-os` 并固定到 commit `ca10a60`，用于读取每实例的 `run_script.sh`、`parser.py` 与 Dockerfile。

请确保磁盘空间和网络环境充足。
```

## 运行示例

请先设置 `DASHSCOPE_API_KEY`，确认主机能为单个容器提供以下资源。本例只跑一题，允许模型最多交互 250 步，测试阶段另有 1800 秒的超时。

```python
import os
from evalscope import TaskConfig, run_task
from evalscope.api.agent import NativeAgentConfig
from evalscope.config import SandboxTaskConfig

task_cfg = TaskConfig(
    model='qwen3.8-flash',
    api_url='https://dashscope.aliyuncs.com/compatible-mode/v1',
    api_key=os.environ['DASHSCOPE_API_KEY'],
    datasets=['swe_bench_pro'],
    agent_config=NativeAgentConfig(max_steps=250, command_timeout=60),
    dataset_args={'swe_bench_pro': {'extra_params': {'eval_timeout': 1800}}},
    sandbox=SandboxTaskConfig(default_config={
        'platform': 'linux/amd64',
        'memory_limit': '12g',
        'cpu_limit': 4.0,
    }),
    eval_batch_size=1,
    limit=1,
)
run_task(task_cfg)
```

报告中的准确率是成功解决的问题比例。遇到失败样本时，请对照补丁和测试日志，区分补丁未通过测试与环境未能启动。

中间产物保存在 `outputs/<timestamp>/swe_bench_pro_log/<instance_id>/`：
- `workspace/patch.diff`：模型提交的补丁
- `workspace/stdout.log` / `workspace/stderr.log`：测试运行的日志
- `workspace/output.json`：`parser.py` 解析后的结构化测试结果
- `container.log`：容器整体执行日志

## 参数说明

`agent_config` 中的 `max_steps` 限制每题交互步数，`command_timeout` 设置每条命令的默认超时秒数。默认使用工具调用。如模型只支持文本，可在 `NativeAgentConfig` 中设置 `strategy='swe_bench_backticks'`。

### `extra_params`（数据集级）

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `eval_timeout` | int | `3600` | 单实例评测超时（秒） |
| `swe_bench_pro_repo_path` | str | `''` | 已有 `SWE-bench_Pro-os` 克隆的本地路径；留空则自动克隆并固定到 `ca10a60` |
| `dockerhub_username` | str | `jefzda` | 托管 sweap-images 的 DockerHub 用户/组织名 |

### `sandbox.default_config`（任务级，推理与评测共用）

这里的资源限制同时作用于模型编辑代码和运行测试两个阶段。

| 字段 | 类型 | 默认 | 说明 |
|------|------|------|------|
| `platform` | str | `linux/amd64` | 容器平台。sweap-images 仅提供 amd64 镜像，Apple Silicon 需保持此默认值（通过 QEMU 模拟）|
| `memory_limit` | str | `4g`（ms-enclave 默认） | 容器内存上限，例如 `'8g'`、`'12g'`。**强烈建议显式设置**，部分实例（如 NodeBB）的测试运行容易 OOM-Killed |
| `cpu_limit` | float | `2.0`（ms-enclave 默认） | 容器 CPU 数配额。多核机器建议提升至 4 以上以加速测试 |
| `network_enabled` | bool | `true` | 容器内是否启用网络 |

## 常见问题

### 1. `OOM-Killed` / 测试中途容器被杀

在上面示例的 `default_config` 中将 `memory_limit` 改为 `'16g'`，并检查 Docker 可用内存。

### 2. Apple Silicon 上速度极慢

sweap-images 是 amd64-only 镜像，在 Apple Silicon 上通过 QEMU 模拟运行，**单实例评测可能耗时 10–30 分钟**。这是预期行为，可考虑：
- 在 amd64 Linux 机器上运行；或
- 提升 `eval_timeout`（默认 3600 秒可能不够）；
- 减小 `eval_batch_size`，避免过多容器并发导致主机过载。

### 3. `git clone https://github.com/scaleapi/SWE-bench_Pro-os.git` 失败

网络受限时自动克隆会失败。可手动克隆并通过参数传入：

```bash
git clone https://github.com/scaleapi/SWE-bench_Pro-os.git /path/to/SWE-bench_Pro-os
git -C /path/to/SWE-bench_Pro-os checkout ca10a60
```

在创建 `TaskConfig` 之前定义以下字典。将仓库路径换成本地实际路径，在 `TaskConfig` 中使用 `dataset_args=dataset_args`。

```python
dataset_args = {
    'swe_bench_pro': {
        'extra_params': {
            'eval_timeout': 1800,
            'swe_bench_pro_repo_path': '/path/to/SWE-bench_Pro-os',
        },
    },
}
```

### 4. DockerHub 拉取速率限制 / 拉取失败

登录 Docker Hub 后重试。

```bash
docker login
```

或先用 `docker pull jefzda/sweap-images:<tag>` 预热常用镜像。

### 5. `docker_image missing for instance ...`

确认数据集为 `ScaleAI/SWE-bench_Pro`，自定义数据保留了 `repo` 和 `instance_id` 字段。

### 6. `Missing run_script for instance_xxx`

检查本地仓库是否位于 `ca10a60` 且包含对应实例。可按第 3 项将 `swe_bench_pro_repo_path` 指向完整副本。

### 7. `pip install evalscope[sandbox]` 找不到 docker SDK

确认环境中 docker SDK 与 ms-enclave 已安装：

```bash
python -c "from importlib.metadata import version; print(version('docker'), version('ms-enclave'))"
```

## 引用

- Paper: [SWE-bench_Pro](https://scale.com/research/swe-bench-pro)
- Repo: <https://github.com/scaleapi/SWE-bench_Pro-os>
- Dataset: <https://huggingface.co/datasets/ScaleAI/SWE-bench_Pro>
