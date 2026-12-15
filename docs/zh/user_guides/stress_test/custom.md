# 自定义使用

如果服务使用 OpenAI Chat Completions 协议，先看[常用压测示例](examples.md)。下面用两个独立脚本说明如何为特殊接口改写请求、从自己的文件读取问题。两个脚本都跳过额外的连通性测试，各发一个请求。已有结果时，可以直接[查询慢请求](#自定义结果分析)。

两个脚本都需要[安装压测依赖](quick_start.md)。将 `MODEL_NAME` 设为服务端的模型名称，`CHAT_URL` 设为完整的 `/v1/chat/completions` 地址。需要鉴权时设置 `API_KEY`。如果服务不返回 token 用量，还要把 `TOKENIZER_PATH` 设为与服务匹配的分词器目录或模型 ID。

## 自定义请求 API

假设服务要求每个请求携带不同的 `request_id`，其余字段和流式响应都与 OpenAI 兼容。在同一脚本中注册插件并调用它，就可以沿用内置的消息格式和计数逻辑。

```python
import os
import uuid

from evalscope.perf.arguments import Arguments
from evalscope.perf.main import run_perf_benchmark
from evalscope.perf.plugin.api.openai_api import OpenaiPlugin
from evalscope.perf.plugin.registry import register_api


@register_api('request_id_chat')
class RequestIdChat(OpenaiPlugin):
    def build_request(self, messages, param=None):
        body = super().build_request(messages, param)
        body['request_id'] = uuid.uuid4().hex
        return body


args = Arguments(
    model=os.environ['MODEL_NAME'],
    url=os.environ['CHAT_URL'],
    api_key=os.getenv('API_KEY'),
    tokenizer_path=os.getenv('TOKENIZER_PATH'),
    number=1,
    no_test_connection=True,
    parallel=1,
    max_tokens=16,
    stream=True,
    api='request_id_chat',
    prompt='What is 2 + 3?',
)
run_perf_benchmark(args)
```

在服务端检查请求中是否有 `request_id`。确认报告显示请求成功，并在回答有内容时检查输出 token 数是否大于 0。插件优先读 `usage`。如果没有用量信息，它会拼接各块的 `delta.content`，再用分词器估算。若服务拒绝额外字段，删除添加 `request_id` 的那行或换成服务实际要求的字段。

## 自定义数据集

纯文本每行一题可直接用 `--dataset line_by_line`。如果有自己的 JSONL 格式，例如问题存放在 `question` 字段，将下面一行保存为 `questions.jsonl`。

```json
{"question": "What is 2 + 3?"}
```

在文件所在目录运行以下脚本。把 `question` 换成自己的字段名即可复用。

```python
import json
import os

from evalscope.perf.arguments import Arguments
from evalscope.perf.main import run_perf_benchmark
from evalscope.perf.plugin.datasets.base import DatasetPluginBase
from evalscope.perf.plugin.registry import register_dataset


@register_dataset('question_jsonl')
class QuestionDataset(DatasetPluginBase):
    def build_messages(self):
        for line in self.dataset_line_by_line(self.query_parameters.dataset_path):
            if line.strip():
                question = json.loads(line)['question']
                yield [{'role': 'user', 'content': question}]


args = Arguments(
    model=os.environ['MODEL_NAME'],
    url=os.environ['CHAT_URL'],
    api_key=os.getenv('API_KEY'),
    tokenizer_path=os.getenv('TOKENIZER_PATH'),
    number=1,
    no_test_connection=True,
    parallel=1,
    max_tokens=16,
    stream=True,
    dataset='question_jsonl',
    dataset_path='questions.jsonl',
)
run_perf_benchmark(args)
```

检查服务收到的用户消息是否是 `What is 2 + 3?`。确认读取正确后再按需增大 `number` 和 `parallel`。

## 自定义结果分析

在日志中找到 `Save the data base to` 后面的 `benchmark_data.db` 路径，设为环境变量 `PERF_DB`。下面只查询成功请求的数据库行号和首块延迟（秒），按等待时间从长到短列出前 10 条。

```python
import os
import sqlite3
from pathlib import Path

db = Path(os.environ['PERF_DB']).resolve()
with sqlite3.connect(db.as_uri() + '?mode=ro', uri=True) as conn:
    for row in conn.execute(
        'SELECT rowid, first_chunk_latency FROM result '
        'WHERE success = 1 ORDER BY first_chunk_latency DESC LIMIT 10'
    ):
        print(row)
```

## 注意事项

- 固定字段可先用 `--extra-args`，消息模板可用 `--query-template`。
- 对于自定义响应结构，可继承 `DefaultApiPlugin`，实现 `build_request` 和 `parse_responses`，后者返回输入和输出 token 数。若传输协议也不同，还需要实现 `process_request`。
- 若每条请求都要设置单独的输出上限，覆盖 `set_request_max_tokens`，写入服务使用的字段。
