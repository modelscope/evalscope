# 快速开始

用 `evalscope perf` 比较同一模型在不同并发数下的响应速度和吞吐量。先确认请求成功率，再看用户要等多久才能收到首个 token，以及服务每秒能输出多少 token。

## 环境准备

选择一种方式安装 EvalScope 和压测依赖。

::::{tab-set}
:::{tab-item} pip安装
```shell
# 安装额外依赖
pip install -U 'evalscope[perf]'
```
:::

:::{tab-item} 源码安装
```shell
git clone https://github.com/modelscope/evalscope.git
cd evalscope
pip install -e '.[perf]'
```
:::
::::

高并发压测建议使用 Python 3.12 或更高版本。比较不同轮次的结果时，请记录每轮使用的 Python 和 `aiohttp` 版本。EvalScope 在客户端测量首个 token 的等待时间（TTFT），因此客户端任务调度和请求上传也可能计入 TTFT。

## 用一次请求检查托管服务

默认情况下，`evalscope perf` 会在正式压测前发送连通性探测请求。按量计费的服务也可能对这次探测收费。若只想发送一次请求，请同时使用 `--number 1` 和 `--no-test-connection`，并保持预热关闭。

以 SpicyAPI 为例，将 `SPICY_API_KEY` 设为 API 密钥，`SPICY_MODEL` 设为文本模型的完整 ID。使用 `--api openai` 时，EvalScope 会在基础地址后补上 `/chat/completions`。

```bash
evalscope perf \
  --api openai --url https://api.spicyapi.ai/v1 \
  --api-key "$SPICY_API_KEY" --model "$SPICY_MODEL" \
  --prompt "Reply with OK." --max-tokens 16 --no-stream \
  --parallel 1 --number 1 --no-test-connection
```

`--prompt` 直接提供输入，无需下载数据集。如果响应的 `usage` 包含输入和输出的 token 数，EvalScope 就不需要本地分词器。确认成功请求数为 1 后再提高并发。单次请求不足以估算吞吐量。

## 基本使用

示例使用在 A100 上通过 vLLM 部署的 Qwen2.5-0.5B-Instruct，输入和输出各设为 1,024 个 token。请先启动兼容 OpenAI 的模型服务，将 `url`、`model` 和 `tokenizer_path` 换成实际配置。若服务需要认证，请按[参数说明](./parameters.md)设置 API 密钥。

下面的命令和 Python 脚本任选一种。示例依次测试 5 个并发数，共统计 730 个请求，连通性探测请求另计。

::::{tab-set}
:::{tab-item} 命令行启动
```bash
evalscope perf \
  --parallel 1 10 50 100 200 \
  --number 10 20 100 200 400 \
  --model Qwen2.5-0.5B-Instruct \
  --url http://127.0.0.1:8801/v1/chat/completions \
  --api openai \
  --dataset random \
  --max-tokens 1024 \
  --min-tokens 1024 \
  --prefix-length 0 \
  --min-prompt-length 1024 \
  --max-prompt-length 1024 \
  --tokenizer-path Qwen/Qwen2.5-0.5B-Instruct \
  --extra-args '{"ignore_eos": true}'
```
:::

:::{tab-item} Python脚本启动
```python
from evalscope.perf.main import run_perf_benchmark
from evalscope.perf.arguments import Arguments

task_cfg = Arguments(
    parallel=[1, 10, 50, 100, 200],
    number=[10, 20, 100, 200, 400],
    model='Qwen2.5-0.5B-Instruct',
    url='http://127.0.0.1:8801/v1/chat/completions',
    api='openai',
    dataset='random',
    min_tokens=1024,
    max_tokens=1024,
    prefix_length=0,
    min_prompt_length=1024,
    max_prompt_length=1024,
    tokenizer_path='Qwen/Qwen2.5-0.5B-Instruct',
    extra_args={'ignore_eos': True}
)
results = run_perf_benchmark(task_cfg)
```
:::
::::

**参数说明**：

- `parallel`: 请求的并发数，可以传入多个值，用空格隔开
- `number`: 发出的请求的总数量，可以传入多个值，用空格隔开（与`parallel`一一对应）
- `url`: 请求的URL地址
- `model`: 使用的模型名称
- `api`: 使用的API服务，默认为`openai`
- `dataset`: 数据集名称，此处为`random`，表示随机生成数据集，具体使用说明[参考](./examples.md#随机数据集)；更多可用的(多模态)数据集请参考[数据集配置](./parameters.md#数据集配置)
- `tokenizer-path`: 模型的tokenizer路径，用于计算token数量（在random数据集中是必须的）
- `extra-args`: 请求中的额外参数，传入json格式的字符串，例如`{"ignore_eos": true}`表示忽略结束token

```{seealso}
[完整参数说明](./parameters.md)
```

### 输出结果

输出的测试报告总结包括基础信息（模型、数据集、API类型等）以及以下四张表：

1. **Performance Overview**：每个并发配置一行，展示 RPS、输出吞吐量、成功率等标量指标
2. **Per-Request Metrics**：每个配置的延迟、TTFT、TPOT、输入/输出 token 数等分布指标（avg / p50 / p99）
3. **Per-Trace Metrics**：多轮对话模式下的对话级指标（仅多轮模式输出）
4. **Workload Throughput**：全局时间维度的 token 吞吐率（Overall / Last 30s / Steady）

下图用模拟数据展示命令行中的 **Performance Overview**。先看 **Success** 列的成功率，再比较 **RPS**（每秒完成的请求数）和 **Gen/s**（每秒生成的 Token 数）。

![并发数分别为 1、10、50、100 和 200 时的请求数、吞吐量和成功率](https://sail-moe.oss-cn-hangzhou.aliyuncs.com/yunlin/images/evalscope/doc/1_51/performance.webp)

```{note}
- 以上汇总报告针对多个并发数的压测结果，方便用户对比不同并发数下的模型性能表现。单个并发数不会生成该汇总报告。
- 该报告会保存在`outputs/<timestamp>/<model>/performance_summary.txt`中，用户可以根据需要查看。
- 下表中的各项指标解释请参考后续的”指标说明”部分，结果会保存在`outputs/<timestamp>/<model>/benchmark.log`。
```

每个并发数还有一份单独的结果。下面这轮的并发数为 200，400 个请求全部成功，用时 38.31 秒。**Test Duration (s)** 表示从第一个请求开始到最后一个请求结束的实际耗时。即使设置了 `--duration`，到时也只会停止调度新请求，已发出的请求仍需完成，因此实际耗时可能更长。

在 Performance 面板和 HTML 报告中也能按轮比较耗时。缺少记录的轮次显示 `—`，全部缺失时隐藏该列。

```text
Benchmarking summary:
┌───────────────────────────┬───────────────┐
│ Metric                    │         Value │
├───────────────────────────┼───────────────┤
│ ── General ──             │               │
│ Test Duration (s)         │         38.31 │
│ Concurrency               │           200 │
│ Request Rate (req/s)      │         -1.00 │
│ Total / Success / Failed  │ 400 / 400 / 0 │
│ Req Throughput (req/s)    │         10.44 │
│ ── Latency ──             │               │
│ Avg Latency (s)           │         18.78 │
│ TTFT (ms)                 │        717.63 │
│ TPOT (ms)                 │         17.66 │
│ ITL (ms)                  │         17.64 │
│ ── Tokens ──              │               │
│ Avg Input Tokens          │       1024.00 │
│ Avg Output Tokens         │       1024.00 │
│ Output Throughput (tok/s) │      10692.45 │
│ Total Throughput (tok/s)  │      21384.91 │
└───────────────────────────┴───────────────┘
                                                                                         
Percentile results:
┌────────────────┬─────────┬─────────┬─────────┬─────────┬─────────┬─────────┬─────────┬─────────┬─────────┐
│ Metric         │      1% │      5% │     10% │     25% │     50% │     75% │     90% │     95% │     99% │
├────────────────┼─────────┼─────────┼─────────┼─────────┼─────────┼─────────┼─────────┼─────────┼─────────┤
│ Latency (s)    │   17.25 │   17.46 │   17.74 │   18.14 │   18.71 │   19.23 │   20.28 │   20.62 │   20.84 │
│ TTFT (ms)      │  176.30 │  212.60 │  246.76 │  279.87 │  333.79 │ 1082.24 │ 1812.13 │ 2097.23 │ 2319.52 │
│ ITL (ms)       │    0.00 │    0.01 │    0.01 │   10.62 │   15.67 │   20.37 │   26.97 │   32.50 │   50.11 │
│ TPOT (ms)      │   16.61 │   16.80 │   17.02 │   17.31 │   17.76 │   18.06 │   18.18 │   18.28 │   18.36 │
│ Input tokens   │ 1024.00 │ 1024.00 │ 1024.00 │ 1024.00 │ 1024.00 │ 1024.00 │ 1024.00 │ 1024.00 │ 1024.00 │
│ Output tokens  │ 1024.00 │ 1024.00 │ 1024.00 │ 1024.00 │ 1024.00 │ 1024.00 │ 1024.00 │ 1024.00 │ 1024.00 │
│ Output (tok/s) │   49.15 │   49.75 │   50.55 │   53.33 │   54.79 │   56.48 │   57.73 │   58.73 │   59.45 │
│ Total (tok/s)  │   98.30 │   99.50 │  101.09 │  106.66 │  109.58 │  112.97 │  115.46 │  117.45 │  118.89 │
│ Decode (tok/s) │   54.46 │   54.74 │   55.07 │   55.38 │   56.31 │   57.80 │   58.77 │   59.55 │   60.24 │
└────────────────┴─────────┴─────────┴─────────┴─────────┴─────────┴─────────┴─────────┴─────────┴─────────┘
```

### 指标说明

#### 基础指标

| 指标 | 英文名称 | 解释 | 公式 |
|------|----------|------|------|
| 测试总时长 | Test Duration (s) | 整个测试过程从开始到结束所花费的总时间 | 最后一个请求结束时间 - 第一个请求开始时间 |
| 并发数 | Concurrency | 同时发送请求的客户端数量 | 预设值 |
| 请求速率 | Request Rate (req/s) | 目标请求调度速率；-1 表示不做速率节流，默认 closed-loop 模式下仍受 `--parallel` 并发上限约束 | 预设值 |
| 总请求数 / 成功数 / 失败数 | Total / Success / Failed | 在整个测试过程中发送的所有请求数量及其成功与失败数 | 成功请求数 + 失败请求数 |
| 请求吞吐量 | Req Throughput (req/s) | 每秒钟成功处理的平均请求数 | 成功请求数 / 测试总时长 |
| 平均延迟 | Avg Latency (s) | 从发送请求到接收完整响应的平均时间 | 总延迟时间 / 成功请求数 |
| 平均首token时间 | TTFT (ms) | 从发送请求到接收到第一个响应标记的平均时间 | 总首chunk延迟 / 成功请求数 |
| 平均每个输出 token 的耗时 | TPOT (ms) | 首个 token 之后，平均生成一个 token 需要多久 | 对有解码阶段的流式请求，取各请求 TPOT 的平均值 |
| 平均输出间隔 | ITL (ms) | 流式响应中相邻输出块的平均到达间隔，一个块可能包含多个 token | 所有输出间隔之和 / 间隔数量 |
| 稳态输出token间时延 | Steady ITL (ms) | 仅在设置 `--enable-pd-metrics` 时输出；排除每个请求第一个输出chunk间隔后的平均输出间隔 | 第一个输出间隔之后的总输出chunk间隔 / post-handoff间隔数量 |
| PD交接延迟 | PD Handoff Latency (ms) | 仅在设置 `--enable-pd-metrics` 时输出；首个流式输出chunk之后的第一个输出间隔，可作为PD分离场景下P-D交接延迟的近似指标 | 第一个输出chunk间隔 |
| PD交接额外开销 | PD Handoff Overhead (ms) | 仅在设置 `--enable-pd-metrics` 时输出；扣除稳定decode阶段间隔后的近似P-D交接额外开销 | max(0, 第一个输出chunk间隔 - 后续输出chunk间隔中位数) |
| 平均输入token数 | Avg Input Tokens | 每个请求的平均输入标记数 | 总输入token数 / 成功请求数 |
| 平均输出token数 | Avg Output Tokens | 每个请求的平均输出标记数 | 总输出token数 / 成功请求数 |
| 输出吞吐量 | Output Throughput (tok/s) | 每秒钟输出的平均token数 | 总输出token数 / 测试总时长 |
| 总吞吐量 | Total Throughput (tok/s) | 每秒钟处理的平均token数（输入+输出） | (总输入token数 + 总输出token数) / 测试总时长 |
| 解码速率 | Decode (tok/s) | 汇总表和对比表按平均 TPOT 换算。例如平均 TPOT 为 20 ms，解码速率为 50 tok/s | 1000 / 平均 TPOT（ms） |

#### 多轮对话指标

以下指标仅在多轮对话模式下输出，详细说明请参考[多轮对话压测](./multi_turn.md)。

| 指标 | 英文名称 | 解释 | 公式 |
|------|----------|------|------|
| 平均输入轮数 | Turns/Req | 多轮对话中每个请求的平均历史对话轮数（单轮时为1） | 总输入轮数 / 成功请求数 |
| 近似KV缓存命中率 | Cache Hit (%) | 基于cached token占输入token比例估算的前缀缓存命中率（需服务端开启prefix caching并返回cached_tokens字段） | 总cached token数 / 总输入token数 × 100% |
| 首轮首token延迟 | 1st-Turn TTFT (ms) | 多轮对话中首轮（冷prefill）的平均首token延迟 | 所有首轮TTFT之和 / 对话数 |
| 后续轮首token延迟 | Subseq. TTFT (ms) | 多轮对话中后续轮（可命中prefix cache）的平均首token延迟 | 所有后续轮TTFT之和 / 后续轮请求数 |

#### 投机解码指标

以下指标仅在投机解码场景下输出。

| 指标 | 英文名称 | 解释 | 公式 |
|------|----------|------|------|
| 平均每次解码输出token数 | Decoded Tok/Iter | 每次大模型前向推理（iteration）平均接受的token数，反映draft model的命中效果 | (总输出token数 - 1) / (总chunk数 - 1) |
| 近似投机解码接受率 | Spec. Accept Rate | 投机解码的近似token接受率，由每次解码输出token数推导，越接近1表示draft model越准确 | 1 - 1 / (平均每次解码输出token数) |

#### 百分位指标 (Percentile)

> 以延迟为例，P99 表示约 99% 的请求在这个时间内完成。ITL 则统计相邻输出块之间的间隔，一个请求可以贡献多个间隔。

| 指标 | 英文名称 | 解释 |
|------|----------|------|
| 端到端延迟时间 | Latency (s) | 从发送请求到收完响应的时间。若 TTFT 和 TPOT 均以毫秒计，单次流式请求的延迟（秒）为 `(TTFT + TPOT × (输出 token 数 − 1)) / 1000`。 |
| 首次生成token时间 | TTFT (ms) | 从发送请求到生成第一个token的时间（以毫秒为单位），评估首包延时 |
| 输出间隔 | ITL (ms) | 汇总流式请求中相邻输出块的间隔，再计算分位数。P99 较大时，部分输出可能有较长停顿。 |
| 稳态输出token间时延 | Steady ITL (ms) | 可选 `--enable-pd-metrics` 指标，排除每个请求的第一个输出chunk间隔，只统计后续输出chunk间隔的分位数 |
| PD交接延迟 | PD Handoff Latency (ms) | 可选 `--enable-pd-metrics` 指标，使用第一个输出chunk间隔近似衡量P-D交接延迟 |
| PD交接额外开销 | PD Handoff Overhead (ms) | 可选 `--enable-pd-metrics` 指标，用第一个输出chunk间隔减去后续输出chunk间隔中位数，负值按0处理 |
| 每token延迟 | TPOT (ms) | 生成每个输出token所需的时间（不包含首token，以毫秒为单位），评估解码速度 |
| 输入token数 | Input tokens | 请求中输入的token数量 |
| 输出token数 | Output tokens | 响应中生成的token数量 |
| 输出吞吐量 | Output (tok/s) | 每秒输出的token数量：输出tokens / 端到端延时 |
| 总吞吐量 | Total (tok/s) | 每秒处理的token数量：(输入tokens + 输出tokens) / 端到端延时 |
| 解码速率 | Decode (tok/s) | 每个请求按 `1000 / TPOT（毫秒）` 换算为每秒解码的 token 数，再对这些速率计算分位数。 |

#### Per-Trace 与 Workload Throughput 指标

多轮对话模式下还会输出 **Per-Trace Metrics**（对话级分布指标）和 **Workload Throughput**（全局时间维度token吞吐率）两张表，详细说明请参考[多轮对话压测 — 输出指标](./multi_turn.md#输出指标)。


## 可视化测试结果

### 离线查看单份性能报告

默认生成的 `perf_report.html` 从 CDN 加载 Plotly.js。要另存一份可离线交互的报告，请将 `output_dir` 替换为本次压测中直接包含 `parallel_*` 或 `rate_*` 子目录的路径。

```python
from evalscope.perf.utils.report.generate_report import gen_perf_html_report

gen_perf_html_report(
    output_dir='outputs/<timestamp>/<model>',
    results={},
    args=None,
    output_html_name='perf_report_offline.html',
    offline=True,
)
```

这段代码读取已有结果，无需重新压测。报告只嵌入一份 Plotly.js，文件会增大几 MB。将 `perf_report_offline.html` 单独复制到断网电脑，用浏览器打开即可查看表格和交互式图表，无需启动服务。

### Web Dashboard

压测完成后，在包含 `outputs` 的目录中启动服务。已有服务时，在**性能**页扫描输出根目录即可。

```bash
pip install -U 'evalscope[service]'
evalscope service --host 127.0.0.1 --outputs outputs
```

在**性能**中打开报告，进入**运行明细 → 逐请求**。下图中 8 条请求都成功了，但第 2、6 条回答达到 512 Token 的上限，被截断了。

![8 条成功请求中有 2 条达到输出长度上限，表格列出推理和正文 Token 数](https://sail-moe.oss-cn-hangzhou.aliyuncs.com/yunlin/images/evalscope/doc/webui/20261221-b9926e99/requests-zh.webp)

第 2 条的 512 个输出 Token 中，352 个用于推理，正文只有 160 个。回答不完整时，请检查输出上限是否包含推理 Token。表中的「—」表示该项没有记录。

在[任务页创建压测](../web_tasks.md#创建性能测试)时，可以设置多档并发，[对比延迟和吞吐量](../../get_started/visualization.md#压测结果对比)。

### 使用Wandb

请先安装wandb，并获取对应的[API Key](https://wandb.ai/settings)：
```bash
pip install wandb
```

在评测启动时，额外添加以下参数，即可将测试结果上传wandb server并进行可视化：
```bash
# ...
--visualizer wandb
--name 'name_of_wandb_log'
```  

例如：

![wandb sample](https://modelscope.oss-cn-beijing.aliyuncs.com/resource/wandb_sample.png)

### 使用SwanLab

请先安装SwanLab，并获取对应的[API Key](https://swanlab.cn/space/~/settings)

```bash
pip install swanlab
```

在评测启动时，额外添加以下参数，即可将测试结果上传swanlab server并进行可视化：
```bash
# ...
--visualizer swanlab
--name 'name_of_swanlab_log'
```

例如：

![swanlab sample](https://sail-moe.oss-cn-hangzhou.aliyuncs.com/yunlin/images/evalscope/swanlab.png)

如果希望仅[使用SwanLab本地看板模式](https://docs.swanlab.cn/guide_cloud/self_host/offline-board.html)，先安装swanlab离线看板：

```bash
pip install 'swanlab[dashboard]'
```

再通过设置如下参数：

```bash
--swanlab-api-key local
```

并通过`swanlab watch <日志路径>`打开本地可视化看板。

### 使用ClearML
请使用如下命令安装ClearML:
```bash
pip install clearml
```

初始化ClearML服务器:
```bash
clearml-init
```

启动测试前添加如下参数:
```bash
# 可使用 CLEARML_PROJECT_NAME 环境变量指定项目名称
--visualizer clearml
--name 'name_of_clearml_task'
```

![clearml sample](https://sail-moe.oss-cn-hangzhou.aliyuncs.com/yunlin/images/evalscope/doc/clearml_vis.jpg)
