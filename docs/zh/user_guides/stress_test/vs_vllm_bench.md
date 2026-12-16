# vLLM Bench vs Evalscope Perf 压测对比

对同一个服务压测，两个工具的吞吐量接近，用户等到首个 token 的时间却可能不同。下表汇总了本文在 A100 80 GB 上的历史记录（vLLM 0.17.0、EvalScope 1.5.0，50 并发、1,000 个请求）。

| 工具 | 输出吞吐量（token/s） | 平均 TTFT（ms） | P99 TTFT（ms） |
| --- | ---: | ---: | ---: |
| vLLM Bench | 10,808.22 | 73.18 | 144.48 |
| EvalScope Perf | 10,530.70 | 113.10 | 430.20 |

P99 首 token 延迟相差约 3 倍。仅凭这轮结果无法确定原因。复现时，先用下文的单请求示例核对服务端收到的参数，再用相同预热条件轮流多次压测，分别比较吞吐量和尾延迟。

---

## TL;DR

先将环境变量 `TOKENIZER_PATH` 设为该模型的本地分词器目录。以下命令使用 8801 端口，启动服务后在另一个终端执行压测。EvalScope 默认会先发一次连通性检查请求，不计入报告中的请求数。

1) 启动 vLLM OpenAI Chat 服务
```bash
VLLM_USE_MODELSCOPE=True CUDA_VISIBLE_DEVICES=0 \
python -m vllm.entrypoints.openai.api_server \
  --model Qwen/Qwen2.5-0.5B-Instruct \
  --gpu-memory-utilization 0.5 \
  --served-model-name Qwen2.5-0.5B-Instruct \
  --port 8801 \
  --no-enable-prefix-caching
```

2) 用 vLLM Bench 压测（随机数据）
```bash
vllm bench serve \
  --max-concurrency 50 \
  --num-prompts 1000 \
  --host 127.0.0.1 \
  --port 8801 \
  --backend openai-chat \
  --model Qwen2.5-0.5B-Instruct \
  --dataset-name random \
  --random-input-len 100 \
  --random-output-len 100 \
  --tokenizer "$TOKENIZER_PATH" \
  --endpoint /v1/chat/completions \
  --ignore-eos
```

3) 用 Evalscope Perf 压测（随机数据）
```bash
evalscope perf \
  --parallel 50 \
  --number 1000 \
  --log-every-n-query 1000 \
  --model Qwen2.5-0.5B-Instruct \
  --url http://127.0.0.1:8801/v1/chat/completions \
  --api openai \
  --dataset random \
  --max-tokens 100 \
  --prefix-length 0 \
  --min-prompt-length 100 \
  --max-prompt-length 100 \
  --tokenizer-path Qwen/Qwen2.5-0.5B-Instruct \
  --extra-args '{"ignore_eos": true}'
```

---

## 环境与前置条件

- 硬件：A100 80G
- 版本：
  - vLLM: v0.17.0
  - evalscope: v1.5.0

注意：
- 若使用 ModelScope 权重，设置 `VLLM_USE_MODELSCOPE=True` 并提供对应 tokenizer 路径。
- 端点统一使用 OpenAI Chat `/v1/chat/completions`，保障请求体结构一致。

---

## 启动服务

使用 OpenAI Chat 端点（推荐）：
```bash
VLLM_USE_MODELSCOPE=True CUDA_VISIBLE_DEVICES=0 \
python -m vllm.entrypoints.openai.api_server \
  --model Qwen/Qwen2.5-0.5B-Instruct \
  --gpu-memory-utilization 0.5 \
  --served-model-name Qwen2.5-0.5B-Instruct \
  --port 8801 \
  --no-enable-prefix-caching
```

提示：
- `--gpu-memory-utilization` 适度保守，避免 OOM。
- 若自定义 `--served-model-name`，请确保压测端的 `--model` 一致。
- `--no-enable-prefix-caching` 避免缓存影响压测结果。

---

## 参数对齐指南

为确保 apples-to-apples，请对齐以下参数：

- 并发与请求量
  - vLLM: `--max-concurrency` ↔ Evalscope: `--parallel`
  - vLLM: `--num-prompts` ↔ Evalscope: `--number`
- 端点与协议
  - vLLM: `--backend openai-chat` / `--endpoint /v1/chat/completions`
  - Evalscope: `--api openai` + `--url http://host:port/v1/chat/completions`
- 模型名
  - vLLM: `--model ...`
  - Evalscope: `--model ...`（仅用于填充请求体 model 字段）
- 数据生成（随机）
  - vLLM: `--dataset-name random --random-input-len N --random-output-len M`
  - Evalscope: `--dataset random --min-prompt-length N --max-prompt-length N --max-tokens M --prefix-length 0`
- Tokenizer（模板一致）
  - vLLM: `--tokenizer /path/to/tokenizer`
  - Evalscope: `--tokenizer-path <same-as-above-or-model-id>`
- 解码控制
  - vLLM: `--ignore-eos`
  - Evalscope: `--extra-args '{"ignore_eos": true}'`

---

## 一致性校验：最小示例（1 并发 / 1 请求）

vLLM：
```bash
vllm bench serve \
  --max-concurrency 1 \
  --num-prompts 1 \
  --host 127.0.0.1 \
  --port 8801 \
  --backend openai-chat \
  --model Qwen2.5-0.5B-Instruct \
  --dataset-name random \
  --random-input-len 100 \
  --random-output-len 100 \
  --tokenizer "$TOKENIZER_PATH" \
  --endpoint /v1/chat/completions \
  --ignore-eos
```

示例日志（节选）：
```text
INFO ... Received request ... params: SamplingParams(n=1, presence_penalty=0.0, frequency_penalty=0.0, repetition_penalty=1.1, temperature=0.0, top_p=1.0, top_k=0, min_p=0.0, seed=None, stop=[], stop_token_ids=[], bad_words=[], include_stop_str_in_output=False, ignore_eos=True, max_tokens=100, min_tokens=0, logprobs=None, prompt_logprobs=None, skip_special_tokens=True, spaces_between_special_tokens=True, truncate_prompt_tokens=None, guided_decoding=None, extra_args=None), prompt_token_ids: None, prompt_embeds shape: None, lora_request: None, prompt_adapter_request: None.
```

Evalscope：
```bash
evalscope perf \
  --parallel 1 \
  --number 1 \
  --log-every-n-query 500 \
  --model Qwen2.5-0.5B-Instruct \
  --url http://127.0.0.1:8801/v1/chat/completions \
  --api openai \
  --dataset random \
  --max-tokens 100 \
  --prefix-length 0 \
  --min-prompt-length 100 \
  --max-prompt-length 100 \
  --tokenizer-path Qwen/Qwen2.5-0.5B-Instruct \
  --extra-args '{"ignore_eos": true}'
```

示例日志（节选）：
```text
INFO ... Received request ... params: SamplingParams(n=1, presence_penalty=0.0, frequency_penalty=0.0, repetition_penalty=1.1, temperature=0.0, top_p=1.0, top_k=0, min_p=0.0, seed=None, stop=[], stop_token_ids=[], bad_words=[], include_stop_str_in_output=False, ignore_eos=True, max_tokens=100, min_tokens=0, logprobs=None, prompt_logprobs=None, skip_special_tokens=True, spaces_between_special_tokens=True, truncate_prompt_tokens=None, guided_decoding=None, extra_args=None), prompt_token_ids: None, prompt_embeds shape: None, lora_request: None, prompt_adapter_request: None.
```

这两条日志可以核对服务端收到的生成参数。客户端怎样计时、请求何时排队，还要结合规模压测的结果判断。

---

## 规模压测：50 并发 / 1000 请求

vLLM：
```bash
vllm bench serve \
  --max-concurrency 50 \
  --num-prompts 1000 \
  --host 127.0.0.1 \
  --port 8801 \
  --backend openai-chat \
  --model Qwen2.5-0.5B-Instruct \
  --dataset-name random \
  --random-input-len 100 \
  --random-output-len 100 \
  --tokenizer "$TOKENIZER_PATH" \
  --endpoint /v1/chat/completions \
  --ignore-eos
```

vLLM 输出：
```text
============ Serving Benchmark Result ============
Successful requests:                     1000
Failed requests:                         0
Maximum request concurrency:             50
Benchmark duration (s):                  9.25
Total input tokens:                      100000
Total generated tokens:                  100000
Request throughput (req/s):              108.08
Output token throughput (tok/s):         10808.22
Peak output token throughput (tok/s):    11399.00
Peak concurrent requests:                176.00
Total token throughput (tok/s):          21616.43
---------------Time to First Token----------------
Mean TTFT (ms):                          73.18
Median TTFT (ms):                        74.81
P99 TTFT (ms):                           144.48
-----Time per Output Token (excl. 1st token)------
Mean TPOT (ms):                          3.85
Median TPOT (ms):                        3.85
P99 TPOT (ms):                           4.14
---------------Inter-token Latency----------------
Mean ITL (ms):                           3.86
Median ITL (ms):                         3.63
P99 ITL (ms):                            12.26
==================================================
```

Evalscope：
```bash
evalscope perf \
  --parallel 50 \
  --number 1000 \
  --log-every-n-query 1000 \
  --model Qwen2.5-0.5B-Instruct \
  --url http://127.0.0.1:8801/v1/chat/completions \
  --api openai \
  --dataset random \
  --max-tokens 100 \
  --prefix-length 0 \
  --min-prompt-length 100 \
  --max-prompt-length 100 \
  --tokenizer-path Qwen/Qwen2.5-0.5B-Instruct \
  --extra-args '{"ignore_eos": true}'
```

Evalscope 输出：
```text
Benchmarking summary:
+-----------------------------------+------------+
| Key                               |      Value |
+===================================+============+
| Time taken for tests (s)          |     9.4961 |
+-----------------------------------+------------+
| Number of concurrency             |    50      |
+-----------------------------------+------------+
| Request rate (req/s)              |    -1      |
+-----------------------------------+------------+
| Total requests                    |  1000      |
+-----------------------------------+------------+
| Succeed requests                  |  1000      |
+-----------------------------------+------------+
| Failed requests                   |     0      |
+-----------------------------------+------------+
| Output token throughput (tok/s)   | 10530.7    |
+-----------------------------------+------------+
| Total token throughput (tok/s)    | 21061.2    |
+-----------------------------------+------------+
| Request throughput (req/s)        |   105.307  |
+-----------------------------------+------------+
| Average latency (s)               |     0.4663 |
+-----------------------------------+------------+
| Average time to first token (s)   |     0.1131 |
+-----------------------------------+------------+
| Average time per output token (s) |     0.0036 |
+-----------------------------------+------------+
| Average inter-token latency (s)   |     0.0037 |
+-----------------------------------+------------+
| Average input tokens per request  |    99.999  |
+-----------------------------------+------------+
| Average output tokens per request |   100      |
+-----------------------------------+------------+
2026-03-16 11:18:02 - evalscope - INFO:
Percentile results:
+-------------+----------+---------+----------+-------------+--------------+---------------+----------------+---------------+
| Percentiles | TTFT (s) | ITL (s) | TPOT (s) | Latency (s) | Input tokens | Output tokens | Output (tok/s) | Total (tok/s) |
+-------------+----------+---------+----------+-------------+--------------+---------------+----------------+---------------+
|     10%     |  0.0532  |   0.0   |  0.003   |   0.3699    |     100      |      100      |    167.0738    |   334.1475    |
|     25%     |  0.0802  | 0.0025  |  0.003   |   0.3836    |     100      |      100      |    190.1434    |   380.2868    |
|     50%     |  0.0949  | 0.0029  |  0.0032  |   0.4225    |     100      |      100      |    236.7219    |   473.4438    |
|     66%     |  0.1054  | 0.0031  |  0.0039  |   0.4846    |     100      |      100      |    253.8581    |   507.7162    |
|     75%     |  0.1136  | 0.0033  |  0.004   |    0.526    |     100      |      100      |    260.8281    |   521.6561    |
|     80%     |  0.1398  | 0.0036  |  0.0041  |   0.5509    |     100      |      100      |    264.4042    |   528.8084    |
|     90%     |  0.163   | 0.0052  |  0.0043  |   0.5985    |     100      |      100      |    270.4783    |   540.9567    |
|     95%     |  0.4063  | 0.0067  |  0.005   |    0.738    |     100      |      100      |    276.9653    |   553.9306    |
|     98%     |  0.4287  | 0.0108  |  0.0055  |   0.8134    |     100      |      100      |    287.3055    |   574.6111    |
|     99%     |  0.4302  | 0.0141  |  0.0059  |   0.8161    |     100      |      100      |    293.9073    |   587.8146    |
+-------------+----------+---------+----------+-------------+--------------+---------------+----------------+---------------+
```
---

## 指标口径与命名对照

- 成功/失败请求
  - vLLM: Successful requests
  - Evalscope: Succeed/Failed requests
- 吞吐（请求）
  - vLLM: Request throughput (req/s)
  - Evalscope: Request throughput (req/s)
- 吞吐（Token）
  - vLLM: Output token throughput / Total Token throughput
  - Evalscope: Output token throughput / Total token throughput
- 时延（单位差异）
  - vLLM: ms（TTFT/TPOT/ITL）
  - 本文的 EvalScope 1.5.0 日志以秒记录 TTFT、TPOT、ITL 和总延迟。当前报告中前三项以毫秒显示，Latency 仍用秒。请按表头换算，例如旧表的 0.4302 秒等于 430.2 毫秒。
  - 换算：1 ms = 0.001 s
- 分位数
  - Evalscope 默认打印多分位（10/25/50/75/90/95/98/99%），便于 tail 分析

---

## 常见误差来源与排查建议

- 流式/非流式一致
  - 两者默认按 token 流式统计。确保未混用非流式路径，以免 TTFT/ITL 口径不一致。
- 结束条件一致
  - `ignore_eos` 与 `stop` 配置需一致，否则输出长度与 TPOT/ITL 会偏差。
- Tokenizer 与模板一致
  - 指定相同 `--tokenizer`/`--tokenizer-path`，确保 Chat 模板一致（如 Qwen）。
- 解码参数一致
  - 将 temperature 设为 0、top_p=1、top_k=0；如有 `repetition_penalty`，保持一致。
- 预热
  - 大并发前建议做一次小批量请求预热，减少首次编译/加载影响。
- 连接与并发
  - 端侧连接池、Keep-Alive、DNS 解析等均会影响 TTFT；尽量在同一节点内回环（127.0.0.1）测试。
- 资源争用
  - 后台任务、NVLink/PCIe 带宽等对尾部时延影响显著；测试时保持环境稳定。
