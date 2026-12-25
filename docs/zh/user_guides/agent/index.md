# Agent 评测

你可以让 EvalScope 运行评测任务，也可以导入已有的 Agent 轨迹，检查工具调用和最终回答。

![EvalScope Agent 评测架构。基准决定任务环境和评分方式，Agent 执行任务，外部轨迹也可单独导入。](https://sail-moe.oss-cn-hangzhou.aliyuncs.com/yunlin/images/evalscope/doc/agent/20261225-b819267d/agent-evaluation-zh.webp){.evalscope-zoomable}

以 Terminal-Bench 为例，选择 Codex 和 E2B 后，Harbor 在 E2B 中准备题目环境，EvalScope 在其中启动 Codex。Codex 可以直连模型，也可以通过 Agent Bridge 转发请求。任务结束后，Harbor 运行官方测试，EvalScope 在报告中展示得分和执行轨迹。

## 从你要做的事开始

| 你的目标 | 从哪里开始 |
|---|---|
| 测模型直接答题，或使用基准自带的 Agent | 省略 `agent_config`，沿用基准默认流程 |
| 让模型用 Python 等工具解题 | [内置 AgentLoop](native.md) |
| 用 Codex、Claude Code 或 DSH 跑题，或切换 Docker 和 E2B | [运行 Agent](execution.md) |
| 模型只提供 Chat Completions，CLI 需要其他协议 | [通过 Bridge 转发](bridge.md) |
| 评测自己运行的 Agent 或给历史轨迹重新打分 | [导入或接收轨迹](../../advanced_guides/custom_dataset/recorded_agent.md) |

## Trace 可视化

[启动 WebUI](../../get_started/visualization.md#安装与启动)，在**评估**中打开报告，选择数据集和**样本详情**。选择一条带轨迹的样本，展开 **Agent Trace**。

时间线按步骤列出模型回复、工具调用和返回值。同一步的多次调用会归在一起。轨迹中记录的推理过程、延迟、Token 用量、沙箱命令、系统提醒和错误也会一并显示。

例如，用户问订单 `A4217` 能否在 18 点前送到。`get_order` 返回运单号 `PKG-7391`，Agent 用这个号码调用 `track_package`。工具返回的预计送达时间为 16:30–17:30，与回答一致。

![Agent 用订单号查询运单，再用运单号查询预计送达时间](https://sail-moe.oss-cn-hangzhou.aliyuncs.com/yunlin/images/evalscope/doc/webui/20261221-b9926e99/trace-zh.webp)

工具卡片把调用和对应的返回放在一起。多个命令共用一次终端输出时，只显示一次。没有记录的输出、耗时或退出码会留空或标为未知。判断任务是否通过，请看样本得分。

```{toctree}
:hidden:

native.md
execution.md
bridge.md
../../advanced_guides/custom_dataset/recorded_agent.md
```

评测后可用[评测诊断](../diagnosis.md)批量查看评分事实、过程发现和代表样本。
