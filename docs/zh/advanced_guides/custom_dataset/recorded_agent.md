# 给录制的 Agent 运行打分

如果已经用 OpenTelemetry 录下了 Agent 的回答和工具调用，可以直接用 EvalScope 离线评分。调整评分规则后，也可以用同一批回答重评，无需再调用模型或工具。

## 试跑仓库自带的两条 OpenTelemetry 录制

安装 EvalScope 后，在 [EvalScope 仓库](https://github.com/modelscope/evalscope)根目录运行[示例脚本](https://github.com/modelscope/evalscope/blob/main/examples/agent/otel_trace_import.py)。脚本会读取仓库中的两道问答题和对应录制。

```bash
python examples/agent/otel_trace_import.py
```

预期结果为 `Num=2`、`Correct=2`、`Score=100%`。以巴黎天气这道题为例，参考答案是 `rainy`。示例要求最终答复包含 `rainy`，且至少一次工具调用的返回值恰好是 `rainy`。证据完整但不符合评分规则时得 0 分。录制缺失或无法确定证据来源时，脚本会在评分前报错。

终端会打印本次运行目录 `outputs/recorded-…`。打开目录下的 `reports/report.html` 查看得分，或在 `predictions/` 中核对最终答复、消息和工具事件。`agent_trace.trial_id` 可用于查找原始录制。

## 准备样本和录制

这个示例适用于按顺序调用工具、工具成功返回、最终答复为文本的单 Agent 任务。若要判断文件是否正确生成、订单是否实际更新，还需要在自定义适配器中检查相应的产物或系统状态。

将题目保存为 UTF-8 编码的 `cases.jsonl`，每行一道题。为每道题指定唯一且稳定的字符串 ID。

```json
{"case_id":"weather-paris","question":"What is the weather in Paris?","answer":"rainy"}
```

在 Agent 应用中启用消息内容采集。每道题对应一次已结束的 `invoke_agent` 调用，在该 span 上记录以下字段。

| 字段 | 填写内容 |
|---|---|
| `evalscope.sample_id` | 与 `case_id` 相同，本例为 `weather-paris`。示例使用 `default` 子集。 |
| `gen_ai.input.messages` | 一条用户消息，正文与 `question` 完全一致。 |
| `gen_ai.output.messages` | 一条助手消息，写入应用实际返回给用户的文本。 |

工具调用必须出现在本次模型输出或 `execute_tool` span 中。提示词里的示例调用不参与评分。

- **调用 ID 和参数**。两处都记录调用时，`tool_call.id` 和 `gen_ai.tool.call.id` 必须相同。参数可写在 `tool_call.arguments` 或 `gen_ai.tool.call.arguments` 中，两处都有时必须一致。
- **工具结果**。记录在 `gen_ai.tool.call.result` 中，或在后续模型输入里用相同的调用 ID 记录 `tool_call_response.response`。

使用 Collector Contrib 时，在配置中定义文件导出器，并把 `file/recorded` 加入现有 `service.pipelines.traces.exporters` 列表。确保评分脚本能读取导出的文件。

```yaml
exporters:
  file/recorded:
    path: /out/traces.jsonl
    format: json
```

## 首次评分与重评

把 `--traces` 指向导出的文件。脚本支持 OTLP JSON、Collector JSONL 和包含带样本标签的 `*.otlp.json` 文件的目录。更换录制后，重新运行这条命令。

```bash
python examples/agent/otel_trace_import.py --data cases.jsonl --traces /out/traces.jsonl
```

如果只修改了评分规则，保留原来的样本 ID 和问题，把下方的 `outputs/recorded-…` 替换为首次评分时打印的运行目录。

```bash
python examples/agent/otel_trace_import.py --data cases.jsonl --rerun-review outputs/recorded-…
```

重评读取已保存的预测和工具结果，无需原始 OTLP 文件。如果有样本缺少匹配的预测或无法追溯工具调用来源，请用完整的原始录制重新执行首次评分。
