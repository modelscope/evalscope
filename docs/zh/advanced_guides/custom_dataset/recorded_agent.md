# 导入和评测 Agent 轨迹

已有 Agent 运行记录时，直接导入文件，或让 Agent 持续上报。**接收时只保存，评分由你发起**。如果你有一批配好参考答案的测试样本，见下方的[批量评测](#batch)。

## 从文件开始

选择一个私有目录保存轨迹。将 `run.otlp.json` 换成你的文件。也支持 Collector JSONL、OTLP protobuf（`.pb`）和 Harbor `trajectory.json`。读取 `trajectory.atif.jsonl` 和 `trajectory.atif-e.jsonl` 需要安装 `atif` 2.0，转换可能丢失 v2 专有字段。

```bash
export EVALSCOPE_TRACE_DIR="$PWD/private-traces"
evalscope trace import run.otlp.json
evalscope trace list
```

将导入结果中的记录键保存到 `KEY`。先查看轨迹，再评估整个任务。

```bash
evalscope trace show "$KEY"
evalscope trace score "$KEY"
```

只评估某个子 Agent 时，把 `show` 显示的对应节点 ID 赋给 `AGENT_SPAN_ID`，将 `42` 换成参考答案。要复评同一份记录，把 `score` 输出的快照路径赋给 `SNAPSHOT_PATH`。

```bash
evalscope trace score "$KEY" --root "$AGENT_SPAN_ID" --reference '42'
evalscope trace rescore "$SNAPSHOT_PATH"
```

## 通过 HTTP 接收轨迹

安装 `evalscope[service]`。设置上述目录后再运行评测，EvalScope 也会将新轨迹保存到这里。对话和工具输出可能含敏感信息。请在发送前脱敏，并限制目录和令牌的访问权限。

配置 `EVALSCOPE_TRACE_TOKEN` 后启动 `evalscope service`，在评测报告页展开“导入或评测执行轨迹”并输入令牌。也可以在已有报告的样本详情中选择“查看轨迹并独立评分”。外部 Agent 可向 `POST /v1/traces` 上报 OTLP/HTTP JSON 或 protobuf，支持 gzip，压缩前后各限 8 MiB。所有轨迹接口使用 `Authorization: Bearer <token>`。HTTP 接收仅保存数据，重复 span 幂等，冲突批次整体拒绝。

| 操作 | 接口 |
|---|---|
| 查看记录和节点 | GET /api/v1/traces 和 GET /api/v1/traces/{key} |
| 评分 | POST /api/v1/traces/score，提交 `{"records":[{"key":"…","version":"…","root":"…","reference":"42"}]}` |
| 复评同一快照 | POST /api/v1/traces/score，提交 `{"snapshot":"…"}` |

使用 `--attempt` 或请求头 `X-EvalScope-Attempt` 显式关联同一次任务。整条任务可通过 `--usage-key` 或 `usage_key` 选择一个来源统计历史用量。子树只沿父子关系展开，不从兄弟分支借用量。工具成功率只统计已知结果，同时报告覆盖率。缺少终局回答时不计算精确匹配。复评生成独立报告，不启动被测模型或沙箱。CLI 可用 `--judge-config` 传入 JudgeConfig JSON 文件，启用 LLM Judge 会额外调用裁判模型。

(batch)=
## 批量评测有参考答案的样本

以下流程按样本匹配录制文件和参考答案，适合已有测试集的严格离线评测。

## 查看示例报告和轨迹

[安装 EvalScope](../../get_started/installation.md) 并下载 [EvalScope 仓库](https://github.com/modelscope/evalscope)。在仓库根目录运行[示例脚本](https://github.com/modelscope/evalscope/blob/main/examples/agent/otel_trace_import.py)。脚本读取仓库里的两条轨迹，无需模型 API 密钥。

```bash
python examples/agent/otel_trace_import.py
```

预期结果为 `Num=2`、`Correct=2`、`Score=100%`。打开终端打印的 `outputs/recorded-…` 目录，在 `reports/report.html` 中查看得分。

以查询巴黎天气为例。请[打开仪表盘](../../user_guides/agent/index.md#trace-可视化)，选择 `recorded-agent` 报告，在**样本详情**中打开这道题的 Agent Trace，核对工具返回的天气与最终回答是否一致。

| 在 Agent Trace 中查看 | 这道题记录的内容 |
|---|---|
| 调用了哪个工具，参数是什么？ | `get_weather`，`{"city": "Paris"}` |
| 工具返回了什么？ | `rainy` |
| 用户最终收到了什么？ | `The weather in Paris is rainy.` |

**如何理解分数？** 示例只要求最终回答包含参考答案，且至少一个工具的返回值与参考答案完全一致。即使查错了城市，或者回答是 `It is not rainy.`，只要工具返回了 `rainy`，这道题仍可能得分。

## 导入自己的轨迹

本例适用于单个 Agent 按顺序调用工具、成功取得结果并返回文本的任务。每条轨迹都需要记录用户问题、最终回答、工具调用和返回值。只有耗时和 Token 用量的记录无法用于评分。

准备两个文件，放在仓库根目录。

1. **评测样本** `cases.jsonl`。每行一道题，包含唯一的字符串 ID、用户的原始问题和你提供的参考答案。
2. **运行轨迹** `traces.jsonl`。每道题对应一次运行。在这次运行的 `invoke_agent` 上记录自定义属性 `evalscope.sample_id`，值与样本的 `case_id` 一致。脚本还会核对问题原文。

以下是 `cases.jsonl` 的一行示例。仓库中的[巴黎天气轨迹](https://github.com/modelscope/evalscope/blob/main/tests/agent/fixtures/otel/0.otlp.json)使用相同的样本 ID `0`。

```json
{"case_id":"0","question":"What is the weather in Paris?","answer":"rainy"}
```

::::{dropdown} 如何用 OpenTelemetry Collector 导出轨迹？
在 Collector Contrib 配置中加入以下文件导出器，并将 `file/recorded` 加入已有的 `service.pipelines.traces.exporters` 列表。将导出的 `/out/traces.jsonl` 复制到仓库根目录，或直接把脚本的 `--traces` 指向可读取的文件。

```yaml
exporters:
  file/recorded:
    path: /out/traces.jsonl
    format: json
```
::::

::::{dropdown} 我的 OTLP 文件需要哪些字段？
在 Agent 应用中启用消息内容采集。每条轨迹只能有一次已完成的 `invoke_agent`，模型和工具调用不能重叠。可对照[示例采集代码](https://github.com/modelscope/evalscope/blob/main/tests/agent/fixtures/otel/_generate.py)检查 `gen_ai.operation.name` 和对应属性。

| 记录位置 | 字段与要求 |
|---|---|
| `invoke_agent` | `evalscope.sample_id` 对应 `case_id`。省略 `evalscope.subset` 时使用 `default`。 |
| `invoke_agent` | `gen_ai.input.messages` 包含一条与 `question` 完全一致的用户消息。`gen_ai.output.messages` 包含一条实际返回给用户的助手消息。 |
| 模型输出或 `execute_tool` | 在模型输出的 `tool_call` 中记录 `id`、`name`、`arguments`，或在工具 span 中记录 `gen_ai.tool.call.id`、`gen_ai.tool.name`、`gen_ai.tool.call.arguments`。两处都记录时，内容必须一致。 |
| `execute_tool` 或后续模型输入 | 用 `gen_ai.tool.call.result` 记录返回值，或在后续模型输入中用相同调用 ID 记录 `tool_call_response.response`。提示词里的示例调用不能作为评分依据。 |
::::

在仓库根目录运行以下命令。`--traces` 也可以指向单个 OTLP JSON 文件或包含多个 `*.otlp.json` 文件的目录。

```bash
python examples/agent/otel_trace_import.py --data cases.jsonl --traces traces.jsonl
```

如果想用上面的一行样本试跑，把 `traces.jsonl` 换成 `tests/agent/fixtures/otel/0.otlp.json`，预期结果为 `Correct=1`。记下本次运行目录，重评时会用到。

如果脚本在评分前报错，请检查样本 ID 是否重复、问题是否一致，以及每次工具调用是否都有对应的返回值。记录不完整会中止导入，只有成功导入后未通过评分规则的样本才会得 0 分。

## 修改规则后重评

假设你要检查 Agent 是否查询了巴黎，以及答复是否符合天气应用规定的句式。要添加这两项检查，需要修改示例脚本中的 Python 评分函数。

::::{dropdown} Python 示例：核对查询城市、工具结果和答复格式
这条规则只适用于上面的巴黎天气单题样本。在[示例脚本的评分函数](https://github.com/modelscope/evalscope/blob/main/examples/agent/otel_trace_import.py#L115-L122)中，用下面的代码替换 `observations = ...` 和 `correct = ...` 两行，与保留的 `return Score(...)` 对齐。

```python
calls = {
    call.id
    for message in task_state.messages
    if message.role == 'assistant'
    for call in message.tool_calls or []
    if call.function.name == 'get_weather' and call.function.arguments.get('city') == 'Paris'
}
has_result = any(
    isinstance(message, ChatMessageTool) and message.tool_call_id in calls and message.text == reference
    for message in task_state.messages
)
correct = has_result and original_prediction.strip() == f'The weather in Paris is {reference}.'
```

这段代码按调用 ID 核对巴黎天气查询的返回值。它会拒绝 `It is not rainy.`，也会拒绝意思正确但措辞不同的回答。如果允许自由回答，请按业务要求调整最后一行。
::::

保留原来的样本 ID 和问题，将 `outputs/recorded-…` 换成导入时打印的运行目录。如需对比两份报告，请先另存原报告。

```bash
python examples/agent/otel_trace_import.py --data cases.jsonl --rerun-review outputs/recorded-…
```

重评直接读取已保存的回答和工具结果，无需原始 OTLP 文件。上面的巴黎天气样本符合新规则，仍得 1 分。如果换了问题或轨迹，请用 `--traces` 重新导入。
