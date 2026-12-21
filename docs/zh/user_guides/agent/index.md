# Agent 评测

你可以让 EvalScope 运行评测任务，也可以导入已有的 Agent 轨迹，检查工具调用和最终回答。

## 选择评测方式

| 你想做什么 | 使用方式 |
|---|---|
| 让模型在 GSM8K、AIME 等基准上调用工具，评测模型自身的工具使用能力 | [内置 AgentLoop](native.md) |
| 运行 Claude Code、Codex、OpenCode、Gemini CLI、Hermes 或 DeepSeek Harness 等现成的 Agent CLI，把模型请求转发给被测模型 | [外部 Agent Bridge](bridge.md) |
| 已有 OpenTelemetry 轨迹，想查看历史交互或用新的规则重新评分 | [Agent 离线评测](../../advanced_guides/custom_dataset/recorded_agent.md) |

运行新任务时，可通过 `TaskConfig.agent_config` 选择 AgentLoop 或 Agent Bridge。导入历史轨迹时，示例脚本直接读取文件，无需配置 `agent_config`。

## Trace 可视化

[启动 WebUI](../../get_started/visualization.md#安装与启动)，在**评估**中打开报告，选择数据集和**样本详情**。选择一条带轨迹的样本，展开 **Agent Trace**。

时间线按步骤列出模型回复、工具调用和返回值。同一步的多次调用会归在一起。轨迹中记录的推理过程、延迟、Token 用量、沙箱命令、系统提醒和错误也会一并显示。

例如，用户问订单 `A4217` 能否在 18 点前送到。`get_order` 返回运单号 `PKG-7391`，Agent 用这个号码调用 `track_package`。工具返回的预计送达时间为 16:30–17:30，与回答一致。

![Agent 用订单号查询运单，再用运单号查询预计送达时间](https://sail-moe.oss-cn-hangzhou.aliyuncs.com/yunlin/images/evalscope/doc/webui/20261221-b9926e99/trace-zh.webp)

## 常见问题

**何时使用 `agent_config`，何时依赖基准内置 AgentLoop?**

- **给普通任务增加工具调用**。例如，在 GSM8K 上让模型用 Python 验算，将 `TaskConfig.agent_config` 设为 [`NativeAgentConfig`](native.md)。要评测现成的 Agent CLI，使用 [`ExternalAgentConfig`](bridge.md)。
- **沿用基准自带的工具和环境**。GAIA、SWE-bench Agentic 等基准可省略 `agent_config`。要调整内置模式的策略或步数上限，可在 `NativeAgentConfig` 中设置 `strategy` 或 `max_steps`。通过 `tools` 可以添加工具。如果基准已经提供了同名工具（例如 `bash`），实际调用的仍是基准的工具。
- **使用基准提供的环境运行外部 CLI**。例如，`swe_bench_pro` 为每个样本准备环境。配置[外部 Agent Bridge](bridge.md) 时可省略 `environment`。

其他模式特定的常见问题请见各自子页:[内置 AgentLoop FAQ](native.md#常见问题) · [外部 Agent Bridge FAQ](bridge.md#常见问题)。

```{toctree}
:hidden:

native.md
bridge.md
../../advanced_guides/custom_dataset/recorded_agent.md
```

评测后可用[评测诊断](../diagnosis.md)批量查看评分事实、过程发现和代表样本。
