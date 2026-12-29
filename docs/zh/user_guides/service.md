# EvalScope 服务部署

## 简介

如果要在脚本或 CI 中提交评测任务，可以在一台机器上启动 EvalScope 服务，让客户端通过 HTTP 提交任务、查询进度和获取报告。只想浏览已有报告时，启动服务后直接在浏览器打开 `http://127.0.0.1:9000`。

## 功能特性

- [模型评测](../get_started/parameters.md)通过 `POST /api/v1/eval/invoke` 检查模型在指定数据集上的答题质量。
- [性能压测](./stress_test/parameters.md)通过 `POST /api/v1/perf/invoke` 测量模型服务的延迟和吞吐量。

## 安装环境

### 安装服务组件

在运行 EvalScope 的机器上安装服务组件。

```bash
pip install -U 'evalscope[service]'
```

### 从源码安装

从源码开发时，可以在仓库根目录改用 `pip install -e '.[service]'`。

## 启动服务

### 命令行启动

本机试跑时只监听回环地址。默认的 `evalscope service` 会监听 `0.0.0.0:9000`，远程使用时请限制可访问服务的客户端。

```bash
evalscope service --host 127.0.0.1 --port 9000
```

默认禁止删除已保存的模型评测和性能压测结果。如需允许删除（例如本地服务），请使用 `evalscope service --allow-result-deletion` 启动，或向 `run_service` 传入 `allow_result_deletion=True`。

### Python 代码启动

也可从 Python 启动同一个服务，选择一种启动方式即可。

```python
from evalscope.service import run_service

run_service(host='127.0.0.1', port=9000, debug=False)
```

## API 端点

### 健康检查

在另一个终端执行以下命令。响应中的 `status` 应为 `ok`，表示 EvalScope 已启动。还需单独准备可用的模型服务。

```bash
curl -sS http://127.0.0.1:9000/health
```

## 使用示例

以下示例假设 EvalScope 所在机器的 `8000` 端口运行了兼容 OpenAI 的模型服务，模型名为 `my-model`，本地接口无需密钥。请替换成实际的地址和模型名。若需鉴权，在 JSON 请求体中设置模型服务的 `api_key`。

每次提交都要在请求头 `EvalScope-Task-Id` 中传入一个新的任务 ID。保存这个 ID，后续用它查进度和报告。两个接口都会等待任务结束再返回，请为客户端预留足够时间。

(curl)=
### 模型评测

用 `api_url` 指定模型服务的基地址。第一次先评测一道 GSM8K 题，验证模型能返回答案且评分成功。

默认情况下，EvalScope 不传 `temperature`，由模型 API 决定采样温度。要指定温度，可在请求体中设置 `generation_config.temperature`。

```bash
eval_id="eval-$(date +%s)"
curl -sS http://127.0.0.1:9000/api/v1/eval/invoke \
  -H "EvalScope-Task-Id: $eval_id" \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "my-model",
    "api_url": "http://127.0.0.1:8000/v1",
    "api_key": "EMPTY",
    "datasets": ["gsm8k"],
    "limit": 1
  }'
```

检查返回的 `task_id` 是否和 `$eval_id` 相同，并确认 `status` 为 `completed`。`result` 是结构化结果，`table` 是可读摘要。确认样本数和指标后，可在同一终端下载 HTML 报告。

```bash
curl -fSs "http://127.0.0.1:9000/api/v1/eval/report?task_id=$eval_id" -o evaluation.html
```

### 性能压测

压测的 `url` 需要包含完整的 `/v1/chat/completions` 路径。先用单并发发送两条测试请求，确认连通后再提高并发。服务还可能发送连接检查请求。

```bash
perf_id="perf-$(date +%s)"
curl -sS http://127.0.0.1:9000/api/v1/perf/invoke \
  -H "EvalScope-Task-Id: $perf_id" \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "my-model",
    "url": "http://127.0.0.1:8000/v1/chat/completions",
    "api": "openai",
    "api_key": "EMPTY",
    "number": 2,
    "parallel": 1,
    "max_tokens": 64
  }'
```

确认 `status` 为 `completed` 后，在 `table` 中核对成功请求数，再看延迟和吞吐量。两次请求只能帮助验证配置。下载详细报告时使用本次压测的 ID。

```bash
curl -fSs "http://127.0.0.1:9000/api/v1/perf/report?task_id=$perf_id" -o performance.html
```

### 查看压测报告

下载的 `performance.html` 可以在浏览器中打开。若报告为空，检查任务是否已完成，以及下载时使用的 ID 是否来自这次压测。

### 使用 Python requests

以下脚本展示如何在自动化流程中检查 HTTP 状态和任务状态。

```python
from uuid import uuid4

import requests

task_id = uuid4().hex
response = requests.post(
    'http://127.0.0.1:9000/api/v1/eval/invoke',
    headers={'EvalScope-Task-Id': task_id},
    json={
        'model': 'my-model',
        'api_url': 'http://127.0.0.1:8000/v1',
        'api_key': 'EMPTY',
        'datasets': ['gsm8k'],
        'limit': 1,
    },
    timeout=600,
)
response.raise_for_status()
job = response.json()
if job['status'] != 'completed':
    raise RuntimeError(job)
print(job['task_id'], job['table'])
```

## 注意事项

任务运行期间，可在另一个终端请求 `GET /api/v1/eval/progress?task_id=<任务ID>` 或 `GET /api/v1/perf/progress?task_id=<任务ID>`。将 `progress` 换成 `log` 即可查看日志。客户端等待超时时，先查询原任务再决定是否重试。

## 错误码

- `400` 通常表示缺少任务 ID、参数不完整或地址无效。检查响应中的 `error`。
- `404` 可能是请求路径错误或报告尚未生成。提交任务的路径以 `/invoke` 结尾。
- `500` 表示任务执行失败，使用对应任务 ID 查看日志。
- 收到 HTTP 200 也要检查 `status`。用户中止任务时会返回 `stopped`。

## 示例场景

(qwen)=
### 验证单个模型

替换评测示例的 `model` 和 `api_url`，保留 `limit: 1`。打开报告，确认模型名称正确且 GSM8K 的 `main` 子集只有一条评分记录。

### 比较本地服务在不同并发下的表现

用 `number` 设置正式请求总量，用 `parallel` 设置并发数。比较两次结果时保持输入与生成长度一致，每次提交使用不同的任务 ID。

### 同时评测多个数据集

在 `datasets` 中加入名称，例如 `["gsm8k", "iquiz"]`。`limit` 按子集生效，增加数据集或子集可能增加模型调用量。
