# NL2RepoBench

## 概述

[NL2RepoBench](https://github.com/multimodal-art-projection/NL2RepoBench) 评估编码代理能否根据自然语言规范和一个空项目目录构建一个 Python 仓库。

## 任务描述

- **任务类型**：使用原生 Bash 代理进行仓库生成
- **输入**：位于 `start.md` 中的上游项目规范
- **输出**：完成的 Python 源代码树
- **领域**：Python 库

## 主要特点

- ModelScope 索引包含全部 104 个上游任务。每个仓库都是一个命名子集，拥有独立的预测缓存，并使用带有固定测试配置的相同适配器。
- 代理从固定的上游 Git 修订版本中读取规范。隐藏测试在单独的沙箱中运行。

## 评估说明

- `test_pass_rate` 通过将通过的隐藏测试数量除以该仓库的预期测试总数来计算得分。
  `resolved` 要求所有预期测试均通过。评分器会暂存提交的工作区，保留镜像的打包配置和隐藏测试，并运行任务的官方 setup 和 pytest 命令。
  模型生成的测试文件和 pytest 配置不参与评分。
- 收集错误（Collection errors）与单个测试失败分开报告。空提交以及达到 pytest 时间限制的提交得分为零。如果缺少上游测试资源，或无法启动评分器、获取其报告，则得分不可用。
- 评分容器在离线环境中运行。评分器会使用经过校验和验证的依赖 wheel 包来补充选定的固定镜像。任务的 setup 命令在测试之前运行，setup 失败与测试结果分开报告。
- 评分镜像保护隐藏测试源代码，并保持必需的测试资源可写。评分器统计非特权 pytest 运行器的结果，并将其与退出状态进行核对。它要求目标项目必须从提交的工作区中导入。
- 安装 `evalscope[sandbox]`，启用 E2B 沙箱引擎，并将 `extra_params.grader_template` 设置为具有运行中的 x86-64 Docker 守护进程的模板。它可以拉取来自 GHCR 的固定镜像，或使用具有相同 Docker 镜像 ID 的预加载副本。已验证使用 25,600 MiB 可用磁盘空间构建的模板能够拉取并运行
  `pytorch-grad-cam` 镜像。推理环境默认使用提供商的 `base` 模板并在离线状态下运行。
- 固定的 `pytz` 镜像缺少 `test_zdump.py`，因此评分器报告得分不可用。
  `pyautogui` 键盘测试需要在显示服务器内有一个聚焦的终端。当测试套件尝试读取沙箱运行器无法提供的终端时，评分器报告得分不可用。
- 在 `sandbox.default_config` 中设置共享的 `sandbox_timeout` 和 `env_vars`。在构建 E2B 模板时设置 CPU、内存和磁盘。编码环境接受在
  `agent_config.environment_extra` 中设置 `interpreter` 和 `expected_duration`；使用 `agent_config.command_timeout` 作为 Bash 工具的默认超时时间。

## 属性

| 属性 | 值 |
|----------|-------|
| **基准测试名称** | `nl2repobench` |
| **数据集ID** | [evalscope/NL2RepoBench-Index](https://modelscope.cn/datasets/evalscope/NL2RepoBench-Index/summary) |
| **论文** | [Paper](https://proceedings.mlr.press/v306/ding26j.html) |
| **标签** | `Agent`, `Coding` |
| **指标** | `test_pass_rate`, `resolved` |
| **默认示例数** | 0-shot |
| **评估划分** | `test` |

## 数据统计

| 指标 | 值 |
|--------|-------|
| 总样本数 | 104 |
| 提示词长度（平均值） | 273.56 字符 |
| 提示词长度（最小/最大值） | 267 / 286 字符 |

**各子集统计：**

| 子集 | 样本数 | 提示词平均值 | 提示词最小值 | 提示词最大值 |
|--------|---------|-------------|------------|------------|
| `aiofiles` | 1 | 272 | 272 | 272 |
| `arguably` | 1 | 272 | 272 | 272 |
| `arxiv-mcp-server` | 1 | 280 | 280 | 280 |
| `asteval` | 1 | 271 | 271 | 271 |
| `autojump` | 1 | 272 | 272 | 272 |
| `autopep8` | 1 | 272 | 272 | 272 |
| `autorccar` | 1 | 273 | 273 | 273 |
| `binaryalert` | 1 | 275 | 275 | 275 |
| `bleach` | 1 | 270 | 270 | 270 |
| `boltons` | 1 | 271 | 271 | 271 |
| `boto` | 1 | 268 | 268 | 268 |
| `box` | 1 | 267 | 267 | 267 |
| `cachier` | 1 | 271 | 271 | 271 |
| `cerberus` | 1 | 272 | 272 | 272 |
| `cherry` | 1 | 270 | 270 | 270 |
| `cookiecutter` | 1 | 276 | 276 | 276 |
| `coverage_shield` | 1 | 279 | 279 | 279 |
| `databases` | 1 | 273 | 273 | 273 |
| `dbutils` | 1 | 271 | 271 | 271 |
| `decouple` | 1 | 272 | 272 | 272 |
| `deepdiff` | 1 | 272 | 272 | 272 |
| `deslib` | 1 | 270 | 270 | 270 |
| `dictdatabase` | 1 | 276 | 276 | 276 |
| `docopt-ng` | 1 | 273 | 273 | 273 |
| `emoji` | 1 | 269 | 269 | 269 |
| `fastapi-users` | 1 | 277 | 277 | 277 |
| `flask-restful` | 1 | 277 | 277 | 277 |
| `flasky` | 1 | 270 | 270 | 270 |
| `freezegun` | 1 | 273 | 273 | 273 |
| `frontmatter` | 1 | 275 | 275 | 275 |
| `ftfy` | 1 | 268 | 268 | 268 |
| `funcy` | 1 | 269 | 269 | 269 |
| `fuzzywuzzy` | 1 | 274 | 274 | 274 |
| `gitingest` | 1 | 273 | 273 | 273 |
| `google-images-download` | 1 | 286 | 286 | 286 |
| `graphneuralnetwork` | 1 | 282 | 282 | 282 |
| `humanize` | 1 | 272 | 272 | 272 |
| `icecream` | 1 | 272 | 272 | 272 |
| `ipytest` | 1 | 271 | 271 | 271 |
| `jinja` | 1 | 269 | 269 | 269 |
| `jsonlines` | 1 | 273 | 273 | 273 |
| `justext` | 1 | 271 | 271 | 271 |
| `markdownify` | 1 | 275 | 275 | 275 |
| `markupsafe` | 1 | 274 | 274 | 274 |
| `math-verify` | 1 | 275 | 275 | 275 |
| `mechanicalsoup` | 1 | 278 | 278 | 278 |
| `mootdx` | 1 | 270 | 270 | 270 |
| `more-itertools` | 1 | 278 | 278 | 278 |
| `paillier` | 1 | 272 | 272 | 272 |
| `pandarallel` | 1 | 275 | 275 | 275 |
| `parse` | 1 | 269 | 269 | 269 |
| `pathlib2` | 1 | 272 | 272 | 272 |
| `pdfplumber-stable` | 1 | 281 | 281 | 281 |
| `plac` | 1 | 268 | 268 | 268 |
| `pss` | 1 | 267 | 267 | 267 |
| `pyautogui` | 1 | 273 | 273 | 273 |
| `pyjwt` | 1 | 269 | 269 | 269 |
| `pylama` | 1 | 270 | 270 | 270 |
| `pyperclip` | 1 | 273 | 273 | 273 |
| `pypinyin` | 1 | 272 | 272 | 272 |
| `pyquery` | 1 | 271 | 271 | 271 |
| `pysondb-v2` | 1 | 274 | 274 | 274 |
| `pytest-cov` | 1 | 274 | 274 | 274 |
| `pytestify` | 1 | 273 | 273 | 273 |
| `python-dotenv` | 1 | 277 | 277 | 277 |
| `python-fsutil` | 1 | 277 | 277 | 277 |
| `python-jose` | 1 | 275 | 275 | 275 |
| `python-pathspec` | 1 | 279 | 279 | 279 |
| `python-patterns` | 1 | 279 | 279 | 279 |
| `python-pytest-cases` | 1 | 283 | 283 | 283 |
| `python-slugify` | 1 | 278 | 278 | 278 |
| `pythonprojecttemplate` | 1 | 285 | 285 | 285 |
| `pytorch-grad-cam` | 1 | 280 | 280 | 280 |
| `pytz` | 1 | 268 | 268 | 268 |
| `records` | 1 | 271 | 271 | 271 |
| `requests-html` | 1 | 277 | 277 | 277 |
| `retrying` | 1 | 272 | 272 | 272 |
| `rich-click` | 1 | 274 | 274 | 274 |
| `schedule-master` | 1 | 279 | 279 | 279 |
| `schema` | 1 | 270 | 270 | 270 |
| `six` | 1 | 267 | 267 | 267 |
| `sklearn` | 1 | 271 | 271 | 271 |
| `sortedcontainers` | 1 | 280 | 280 | 280 |
| `sqlparse` | 1 | 272 | 272 | 272 |
| `stable-baselines3` | 1 | 281 | 281 | 281 |
| `stamina` | 1 | 271 | 271 | 271 |
| `structlog` | 1 | 273 | 273 | 273 |
| `synthetic` | 1 | 273 | 273 | 273 |
| `tablib` | 1 | 270 | 270 | 270 |
| `tenacity` | 1 | 272 | 272 | 272 |
| `tinydb` | 1 | 270 | 270 | 270 |
| `tqdm` | 1 | 268 | 268 | 268 |
| `trimming` | 1 | 272 | 272 | 272 |
| `tsfresh` | 1 | 271 | 271 | 271 |
| `typing_extensions` | 1 | 281 | 281 | 281 |
| `uiautomator` | 1 | 275 | 275 | 275 |
| `unidecode` | 1 | 273 | 273 | 273 |
| `unittest-parametrize` | 1 | 284 | 284 | 284 |
| `verifiers` | 1 | 273 | 273 | 273 |
| `voluptuous` | 1 | 274 | 274 | 274 |
| `wifiphisher` | 1 | 275 | 275 | 275 |
| `wsgidav` | 1 | 271 | 271 | 271 |
| `xlrd` | 1 | 268 | 268 | 268 |
| `ydata-profiling` | 1 | 279 | 279 | 279 |

## 样例示例

**子集**: `aiofiles`

```json
{
  "input": [
    {
      "id": "003305e6",
      "content": "Implement the complete Python project described in start.md in the current working directory. Read start.md with Bash and follow the repository layout described there for aiofiles. The coding sandbox is offline. End with a final response once your implementation is ready."
    }
  ],
  "target": "",
  "id": 0,
  "group_id": 0,
  "tools": [
    {
      "name": "bash",
      "description": "Execute a bash command inside the sandbox environment. Returns the combined stdout / stderr output of the command.",
      "parameters": {
        "properties": {
          "command": {
            "type": "string",
            "description": "The bash command to execute."
          },
          "timeout": {
            "type": "number",
            "description": "Maximum execution time in seconds (default: 60).",
            "default": 60
          }
        },
        "required": [
          "command"
        ]
      }
    }
  ],
  "subset_key": "aiofiles",
  "metadata": {
    "instance_id": "aiofiles"
  }
}
```

## 提示模板

**提示模板：**
```text
{question}
```

## 额外参数

| 参数 | 类型 | 默认值 | 描述 |
|-----------|------|---------|-------------|
| `instance_id` | `str` | `None` | 用于选择一个子集的旧版别名。 |
| `agent_template` | `str` | `base` | 纯净的 E2B Python agent 模板。 |
| `grader_template` | `str` | `None` | 包含运行中 Docker daemon 的 E2B 模板。 |
| `grader_timeout` | `int` | `600` | 隐藏 pytest 运行和拉取镜像的时间限制（秒）。 |

## 使用方法

在环境中设置 `E2B_API_KEY` 和 `DASHSCOPE_API_KEY`，以便在官方 E2B 上运行这些示例。
使用 `dataset_args.nl2repobench.subset_list` 按名称选择仓库。限制适用于每个子集。
选择几个子集进行冒烟测试，或省略选择以评估全部 104 个仓库。

### 使用 CLI

```bash
evalscope eval \
    --model qwen3.8-flash \
    --api-url https://dashscope.aliyuncs.com/compatible-mode/v1 \
    --api-key "$DASHSCOPE_API_KEY" \
    --datasets nl2repobench \
    --sandbox '{"enabled":true,"engine":"e2b"}' \
    --dataset-args '{"nl2repobench":{"subset_list":["aiofiles"],"extra_params":{"grader_template":"e2b-with-docker"}}}' \
    --agent-config '{"mode":"native","max_steps":25}' \
    --generation-config '{"temperature":0.0,"max_tokens":6144,"extra_body":{"enable_thinking":false}}' \
    --limit 1
```

### 使用 Python

```python
import os

from evalscope import TaskConfig, run_task

run_task(TaskConfig(
    model='qwen3.8-flash',
    api_url='https://dashscope.aliyuncs.com/compatible-mode/v1',
    api_key=os.environ['DASHSCOPE_API_KEY'],
    datasets=['nl2repobench'],
    sandbox={'enabled': True, 'engine': 'e2b'},
    dataset_args={'nl2repobench': {'subset_list': ['aiofiles'], 'extra_params': {'grader_template': 'e2b-with-docker'}}},
    agent_config={'mode': 'native', 'max_steps': 25},
    generation_config={'temperature': 0.0, 'max_tokens': 6144, 'extra_body': {'enable_thinking': False}},
    limit=1,
))
```
