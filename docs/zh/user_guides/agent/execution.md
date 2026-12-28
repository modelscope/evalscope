# 在 Docker 或 E2B 中运行 Agent

用 `agent_config` 选 Agent，用 `sandbox` 选运行环境。下面用 Codex 跑一道 Terminal-Bench 题，确认环境、模型连接和评分都能工作。

## 在 E2B 跑一道题

```bash
pip install 'evalscope[sandbox,terminal_bench]' 'harbor[e2b]>=0.31.0,<1'
```

在运行 EvalScope 的环境中设置 `E2B_API_KEY` 和百炼模型密钥 `DASHSCOPE_API_KEY`。本机无需安装 Docker、Node.js 或 Codex。直连时沙箱内的程序能读取模型密钥，建议使用限额的任务密钥。

```python
import os

from evalscope import TaskConfig, run_task

config = TaskConfig(
    model='qwen3.8-flash',
    api_url='https://dashscope.aliyuncs.com/compatible-mode/v1',
    api_key=os.environ['DASHSCOPE_API_KEY'],
    datasets=['terminal_bench_v2'],
    dataset_args={'terminal_bench_v2': {'extra_params': {'task_names': ['fix-git']}}},
    agent_config='codex',
    sandbox='e2b',
    limit=1,
)
run_task(config)
```

打开[报告的样本详情](index.md#trace-可视化)，查看工具调用和最后一次回复。`fix-git` 的 `acc=1` 表示通过官方测试。单题结果只用于检查流程。

## 换环境或 Agent

- **本地 Docker**。启动 Docker，将 `sandbox` 改为 `'docker'`。无需 E2B 密钥。
- **调整超时**。例如，`agent_config={'framework': 'dsh', 'timeout': 900}` 限制 CLI 的运行时间，不含安装和验收。使用 Terminus-2 时，在该基准的 `extra_params` 中设置 `agent_timeout_sec`。
- **用命令行**。对应的两个参数是 `--agent-config codex --sandbox e2b`。

| `agent_config` | 直连所需的模型接口 | 支持范围 |
|---|---|---|
| `'codex'` | Responses | 支持外部 CLI 的基准 |
| `'claude-code'` | Anthropic Messages | 同上 |
| `'dsh'`（DeepSeek Harness） | Chat Completions | 同上 |
| `'terminus-2'` | 由 EvalScope 调用模型 | 仅 Harbor 任务，命令在沙箱内执行 |

在 WebUI 新建评测时，API 类型保留「自动判断」即可按 Agent 选择协议。手动指定或已保存的协议优先。

示例中的百炼地址可以复用，省略 `eval_type` 即可。使用其他网关时，确认所选模型支持表中的接口。沙箱需要能访问模型和安装源。安装慢时，可以[预装 CLI](bridge.md#预构建-docker-镜像)。Terminal-Bench 由 Harbor 准备题目环境并执行官方测试，请保留题目镜像和依赖。

## 换基准

替换 `datasets` 并删除上例的 `dataset_args`。省略 `agent_config` 可以恢复基准原有流程。

| 目标 | 怎么改 |
|---|---|
| 用 CLI 解普通文本题 | `datasets=['gsm8k']`，无需配置裁判 |
| 评测搜索任务 | `datasets=['deepsearchqa']`。默认由被测模型评分，评分请求单独计费。要指定其他裁判，设置 `judge.models` |
| 让 CLI 读取 GAIA 附件 | `datasets=['gaia']`，使用 Docker。CLI 使用自己的工具，不会自动继承基准专用工具 |
| 用 JobBench 评测文件交付 | 设置 `datasets=['job_bench']`、`sandbox='docker'`。参考文件只读，交付文件写入 `jobbench_output/`。该基准依赖目录挂载，暂不支持 E2B |
| 使用 Multi-IF、MCP Atlas 等专用交互流程 | 省略外部 CLI，沿用基准原有流程 |

## 怎么选 Direct 和 Bridge

直连时，CLI 自己管理模型请求。EvalScope 的 `generation_config` 不会传给 CLI。需要由 EvalScope 控制生成参数时，选择 Bridge。

默认优先直连。Direct 从 CLI 记录读取可见回复和工具结果，可能看不到每次模型请求。需要逐次检查请求，或后端只支持 Chat Completions 时，使用 [Bridge](bridge.md)。两种方式都在样本的 Agent Trace 中查看。请求失败后不会自动换路线重跑。

已有脚本可继续使用。旧写法的默认行为、私有 E2B 连接和镜像配置见[参数说明](../../get_started/parameters.md)。已有轨迹可[导入并按需评分](../../advanced_guides/custom_dataset/recorded_agent.md)。
