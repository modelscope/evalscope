# Agent 评测

EvalScope 提供 **Agent 评测**，允许模型或成品 Agent CLI 在受控的多轮工具调用循环中完成评测任务，并把完整交互过程录制下来，供 Web 界面回放与复盘。

## 两种模式

| 模式 | 适用场景 | 文档 |
|------|---------|------|
| **内置 AgentLoop** | 给常规 benchmark(GSM8K、AIME、SWE-bench 等)套上多轮工具调用循环，评测**模型自身**的工具使用能力 | [内置 AgentLoop 模式](native.md) |
| **外部 Agent Bridge** | 直接评测 **Claude Code / Codex / OpenCode / Gemini CLI / Hermes / DeepSeek Harness** 等成品 Agent CLI，EvalScope 把 CLI 的 LLM 请求转发到你的评测模型 | [外部 Agent Bridge 模式](bridge.md) |

两种模式都通过 `TaskConfig.agent_config` 配置，一次评测只能选一种。

## Trace 可视化

评测完成后，可以逐题查看模型调用了哪些工具，以及每次调用返回了什么。

1. [安装仪表盘依赖](../../get_started/visualization.md)后，在包含 `outputs` 的目录运行 `evalscope service --host 127.0.0.1 --outputs ./outputs`。
2. 在仪表盘打开报告，选择数据集，进入**样本详情**。
3. 选择带有轨迹的样本，在 Agent Trace 中按步骤查看模型回复、工具调用和返回结果。

视图按时间顺序呈现:

- 每一步的**模型回复**(含推理过程、延迟与 token 用量)
- **工具调用与观察结果**(聚合显示同一步内的多次调用)
- **沙箱内执行的命令**(bash、python_exec 或外部 CLI 实际下发的命令行)
- **系统提醒与异常**(模型未调用工具时的 nudge、解析或工具执行错误)

下图用模拟行程展示一次完整调用。展开 `get_weather`，对照城市、日期和天气结果，检查最终回答中带伞的建议是否有依据。

![Agent 查询车次、规划路线并根据天气结果给出建议](https://sail-moe.oss-cn-hangzhou.aliyuncs.com/yunlin/images/evalscope/doc/1_51/trace-zh.webp)

```{seealso}
Web 仪表盘的整体使用说明(报告对比、样本详情等)请参考 [可视化](../../get_started/visualization.md)。
```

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
```

评测后可用[评测诊断](../diagnosis.md)批量查看评分事实、过程发现和代表样本。
