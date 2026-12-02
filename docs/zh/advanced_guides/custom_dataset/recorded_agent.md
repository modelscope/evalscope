# 给录制的 Agent 运行打分

使用[自定义适配器示例](https://github.com/modelscope/evalscope/blob/main/examples/agent/otel_trace_import.py)，可以给已完成的文本问答 Agent 运行打分。示例要求最终答复包含参考答案，且至少一次工具调用的结果等于参考答案。答错记零分。录制缺少必要证据或存在歧义时，导入会在评分前报错。

## 准备样本和录制

创建 UTF-8 编码的 JSONL 文件，每行一道题。为每道题指定稳定的字符串 ID。

```json
{"case_id":"weather-paris","question":"What is the weather in Paris?","answer":"rainy"}
```

在运行 Agent 的应用里启用消息内容采集。每道题对应一次已结束的 `invoke_agent` 调用，在该 span 上记录以下字段。

- `evalscope.sample_id` 填样本的 `case_id`。示例使用 `default` 子集。
- `gen_ai.input.messages` 包含一条用户消息，正文与数据集里的原始问题完全一致。
- `gen_ai.output.messages` 包含一条助手文本消息。在应用向调用方返回答复时写入实际返回的内容。后续内部模型调用可能生成其他文本。

工具调用必须出现在本轮模型输出或 `execute_tool` span 中。两处都记录时，模型的 `tool_call.id` 与工具 span 的 `gen_ai.tool.call.id` 必须一致。参数可以写入 `tool_call.arguments` 或 `gen_ai.tool.call.arguments`，两处都有时必须一致。工具结果可以来自 `gen_ai.tool.call.result`，也可以来自后续模型输入中具有相同调用 ID 的 `tool_call_response.response`。只出现在提示示例中的工具调用不参与评分。

示例支持顺序执行、工具成功返回且最终答复为文本的单 Agent 任务。依赖沙箱产物或外部系统终态的任务需要额外的评分证据。

在 Collector Contrib 的 traces pipeline 中配置文件导出器。

```yaml
exporters:
  file/recorded:
    path: /out/traces.jsonl
    format: json
```

## 首次评分与重评

安装 EvalScope 后，在仓库根目录运行以下命令。

```bash
python examples/agent/otel_trace_import.py --data cases.jsonl --traces /out/traces.jsonl
```

脚本支持 OTLP JSON、Collector JSONL 和包含带样本标签的 `*.otlp.json` 文件的目录。不传参数可运行随仓库提供的两条 SDK 录制。运行目录的 predictions 保存最终答复、按顺序排列的消息和工具事件，`agent_trace.trial_id` 用于追溯原始录制。

更换录制后，重新执行首次评分命令。若仅调整评分规则，指定相同的样本和原运行目录即可重评。

```bash
python examples/agent/otel_trace_import.py --data cases.jsonl --rerun-review outputs/<run>
```

重评使用已保存的预测和工具结果。每个选中样本都需要有匹配的预测，原 OTLP 文件移走后也可重评。如果旧预测中的工具调用缺少来源 span ID，需要先用原始录制重新导入一次。接入其他任务时，在自定义适配器中写明所需证据和评分规则。
