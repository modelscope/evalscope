# 使用示例

本文按“压测对象 → 输入数据 → 请求参数 → 负载模式 → 结果观测”的顺序给出可直接复制运行的命令。完整参数含义见[参数说明](./parameters.md)，多轮对话场景见[多轮对话压测](./multi_turn.md)。

## 本地模型推理

支持本地 transformers 推理和 vLLM 推理（需先安装 vllm），无需指定 `--url`。`--model` 可填 ModelScope 模型名称（如 `Qwen/Qwen2.5-0.5B-Instruct`），也可直接指定模型权重路径（如 `/path/to/model_weights`）。

**transformers 推理**：指定 `--api local`。

```bash
evalscope perf \
  --model 'Qwen/Qwen2.5-0.5B-Instruct' \
  --number 20 \
  --parallel 2 \
  --api local \
  --dataset openqa
```

可选追加 `--attn-implementation`，取值 `flash_attention_2`、`eager` 或 `sdpa`。

**vLLM 推理**：指定 `--api local_vllm`。

```bash
evalscope perf \
  --model 'Qwen/Qwen2.5-0.5B-Instruct' \
  --number 20 \
  --parallel 2 \
  --api local_vllm \
  --dataset openqa
```

## 输入数据构造

### 固定 prompt

用 `--prompt` 指定单条固定 prompt，所有请求发送相同内容，无需数据集。

```bash
evalscope perf \
  --url 'http://127.0.0.1:8000/v1/chat/completions' \
  --parallel 2 \
  --model 'qwen2.5' \
  --log-every-n-query 10 \
  --number 20 \
  --api openai \
  --temperature 0.9 \
  --max-tokens 1024 \
  --prompt '写一个科幻小说，请开始你的表演'
```

也可以用 `@` 前缀从本地文件读取：

```bash
evalscope perf \
  --url 'http://127.0.0.1:8000/v1/chat/completions' \
  --parallel 2 \
  --model 'qwen2.5' \
  --log-every-n-query 10 \
  --number 20 \
  --api openai \
  --temperature 0.9 \
  --max-tokens 1024 \
  --prompt @prompt.txt
```

### 随机数据集

根据 `prefix-length`、`max-prompt-length` 和 `min-prompt-length` 随机生成 prompt，必需指定 `tokenizer-path`。生成 prompt 的 token 数量在 `prefix_length + min-prompt-length` 和 `prefix_length + max-prompt-length` 之间均匀分布，默认每轮生成一个共享原始 token 前缀（`--prefix-count 1`）。设置 `--prefix-count 7` 可生成七个不同前缀，每个长度为 `--prefix-length` 个 token；每条请求按 `request_index % 7` 使用其中一个。parallel/rate 多轮测试和 SLA 搜索的每轮均独立生成前缀池。

```{note}
由于 chat_template 以及 tokenize 算法的影响，生成的 prompt 的 token 数量可能有些误差，不是精确的指定 token 数量。
```

```bash
evalscope perf \
  --parallel 20 \
  --model Qwen2.5-0.5B-Instruct \
  --url http://127.0.0.1:8801/v1/chat/completions \
  --api openai \
  --dataset random \
  --min-tokens 128 \
  --max-tokens 128 \
  --prefix-length 64 \
  --prefix-count 7 \
  --min-prompt-length 1024 \
  --max-prompt-length 2048 \
  --number 100 \
  --tokenizer-path Qwen/Qwen2.5-0.5B-Instruct \
  --debug
```

```{note}
若需要服务端收到的 token 数与配置精确匹配，可加上 `--tokenize-prompt` 参数。该参数将 prompt 在客户端 tokenize 为 token ID 列表后直接通过 `/v1/completions` 的 `prompt` 字段发送，绕过服务端的重新 tokenize。

服务端将收到恰好 `prefix_length + inner_seq_length` 个 token，落在 `[prefix_length + min-prompt-length, prefix_length + max-prompt-length]` 范围内。min/max prompt length 参数保持现有含义，池大小不会改变这些范围。适用于 vLLM、SGLang、LMDeploy 等支持接收 token ID 的推理框架；不支持 `random_vl` 数据集。
```

前缀池通过顶层 `--prefix-count` / Python `Arguments.prefix_count` 配置，不放入 `--dataset-args`。构造 100 条请求、七个前缀时，两组使用 15 次、五组使用 14 次；98 条请求时每组使用 14 次。warmup 和正式请求连续轮转，任意连续构造区间（包括正式请求区间）中各组数量差最多为 1。请求少于前缀数量时允许部分前缀未使用。过滤、失败或提前停止后的成功请求分布可能改变。

保证针对**原始 token ID**。文本和 chat messages 路径中的 decode、重新分词时的拼接边界合并及长度修正，可能改变前 `prefix_length` 个 token，同组请求也不例外。chat template 还会添加自己的头部 token；不同原始前缀可能解码为相同文本。如需精确的输入 token 前缀，请使用 `--tokenize-prompt`、兼容的 completions 服务及与服务端一致的 tokenizer 词表。

七个前缀不代表缓存命中率为 1/7。实际 prefix-cache 命中取决于服务端机制、缓存容量和淘汰、请求时序。闭环测试连续调度 warmup 和正式请求，因此 warmup 覆盖全部前缀不保证这些请求在正式请求开始前已经完成。开环测试已有等待 warmup 请求全部完成后再发送正式请求的阶段，但请求完成仍不保证所有前缀继续驻留缓存。本功能保持这两种调度行为不变。

### 随机图文数据集

使用 `random_vl` 数据集，随机生成图像和文本输入，在 `random` 基础上增加了图像相关参数（`image-width`、`image-height`、`image-format`、`image-num`）。

```bash
evalscope perf \
  --parallel 20 \
  --model Qwen2.5-VL-3B-Instruct \
  --url http://127.0.0.1:8801/v1/chat/completions \
  --api openai \
  --dataset random_vl \
  --min-tokens 128 \
  --max-tokens 128 \
  --prefix-length 0 \
  --min-prompt-length 100 \
  --max-prompt-length 100 \
  --image-width 512 \
  --image-height 512 \
  --image-format RGB \
  --image-num 1 \
  --number 100 \
  --tokenizer-path Qwen/Qwen2.5-VL-3B-Instruct \
  --debug
```

### 长上下文前缀注入

想用**真实语料**压测 128K/256K 级长上下文时，`random` 数据集虽然能定长，但生成的是高熵无意义 token，无法反映 Prefix-Cache 命中率、MTP 接受率等真实特征；而真实指令集大多只有 4K-8K token，直接把 `target_input_len` 设成 128K 会导致数据被筛空或长短不一。

`prefix_file` 解决这个问题：指定一份长文本语料（书籍、文档、代码库等），框架按 token 预算把它精确切成 `target_input_len − prompt 长度` 的前缀，与短 prompt 拼接，使**每条请求的输入恰好等于目标长度**，同时保持真实人类语言的低熵特征。参数说明见[长上下文前缀注入](./parameters.md#长上下文前缀注入)。

**前缀注入到 system 角色**（推荐，贴近真实 RAG 流量）：

```bash
evalscope perf \
  --parallel 4 \
  --model Qwen2.5-0.5B-Instruct \
  --url http://127.0.0.1:8801/v1/chat/completions \
  --api openai \
  --dataset openqa \
  --tokenizer-path Qwen/Qwen2.5-0.5B-Instruct \
  --dataset-args '{"target_input_len": 8192, "prefix_file": "long_text.txt", "prefix_role": "system"}' \
  --max-tokens 128 \
  --number 20
```

每条请求被构造成 `[{"role": "system", "content": "<长前缀>"}, {"role": "user", "content": "<原始问题>"}]`，服务端上报的 `Input Tokens` 各条完全一致（`avg` = `p50` = `p99` = `max`），便于做单一长度点的性能对照。

**前缀拼进 user 消息**：把 `prefix_role` 改为 `user`，前缀直接拼在用户问题前面，产出单条 user 消息。适用于不希望引入 system 角色的场景。

```bash
evalscope perf \
  --parallel 2 \
  --model Qwen2.5-0.5B-Instruct \
  --url http://127.0.0.1:8801/v1/chat/completions \
  --api openai \
  --dataset openqa \
  --tokenizer-path Qwen/Qwen2.5-0.5B-Instruct \
  --dataset-args '{"target_input_len": 131072, "prefix_file": "long_text.txt", "prefix_role": "user"}' \
  --number 10
```

```{note}
**实操要点**

- **前缀语料准备**：任意 UTF-8 纯文本文件即可。语料 token 数不足以填满预算时会自动循环重复（tile）补齐并打 warning——想完全避免重复，准备一份 token 数大于 `target_input_len` 的语料。
- **别超过服务端上限**：`target_input_len` 需小于服务端的 `max_model_len`（vLLM 可用 `--max-model-len` 调整），否则请求会被拒绝。注意 chat template 本身还会额外占用十几个 token。
- **适用数据集**：`openqa`、`longalpaca`、`line_by_line`（仅纯文本行）、ShareGPT（`share_gpt_zh` / `share_gpt_en`）；均需 `--tokenizer-path`。ShareGPT 按整段对话所有消息内容计量预算，总长已超过 `target_input_len` 的对话会被整条丢弃。
- **不能配 `drop`**：`prefix_file` 与 `input_len_mode="drop"` 互斥（`drop` 只留下已填满目标长度的 prompt，前缀预算恒为 0），配置时会直接报错；定长请用默认的 `cap` 并由前缀补齐。
- **Prefix-Cache 效果**：所有请求共享同一段前缀开头，重复跑同一配置时可观察到 TTFT 显著下降（推理框架命中前缀缓存）。反之，若要测**无缓存**的冷启动性能，请改用 `random` 数据集（它有 `--dataset-offset` 机制保证各轮 prompt 不同）。
- **`/v1/completions` 端点**：该端点不应用 chat template，`prefix_role="system"` 会自动降级为纯文本拼接并打 warning；此时前缀与 prompt 直接相接，拼接处可能发生 token 合并/拆分，实测总长与目标相差约 ±1 token（`prefix_role="user"` 同理，详见[参数说明](./parameters.md#长上下文前缀注入)的“拼接边界”）。
```

## 请求参数配置

### 生成参数与超时

组合使用 `stop`、`stream`、`temperature` 以及读写超时等参数：

```bash
evalscope perf \
  --url 'http://127.0.0.1:8000/v1/chat/completions' \
  --parallel 2 \
  --model 'qwen2.5' \
  --log-every-n-query 10 \
  --read-timeout 120 \
  --connect-timeout 120 \
  --number 20 \
  --max-prompt-length 128000 \
  --min-prompt-length 128 \
  --api openai \
  --temperature 0.7 \
  --max-tokens 1024 \
  --stop '<|im_end|>' \
  --dataset openqa \
  --stream
```

### 自定义请求体

如果线上请求包含固定的系统提示词，可以用 `--query-template` 在压测时保留它。`%m` 会替换成模型名，`%p` 会替换成数据集里的用户输入。下面的例子要求模型简短作答，并为每个问题加上“问题：”前缀。

```bash
evalscope perf \
  --url 'http://127.0.0.1:8000/v1/chat/completions' \
  --parallel 2 \
  --model 'qwen2.5' \
  --log-every-n-query 10 \
  --read-timeout 120 \
  --connect-timeout 120 \
  --number 20 \
  --max-prompt-length 128000 \
  --min-prompt-length 128 \
  --api openai \
  --query-template '{"model": "%m", "messages": [{"role":"system","content":"请简短作答。"},{"role":"user","content":"问题：%p"}], "stream": true, "skip_special_tokens": false, "stop": ["<|im_end|>"], "temperature": 0.7, "max_tokens": 1024}' \
  --dataset openqa
```

使用 `--api openai` 时，最后一条含 `%p` 的模板消息会应用到每条用户消息。其他模板消息在每个请求中各保留一份。假设开启 `--multi-turn`，第一轮问“法国的首都在哪？”，第二轮问“那里有什么景点？”，第二次请求的 `messages` 如下。

```json
[
  {"role": "system", "content": "请简短作答。"},
  {"role": "user", "content": "问题：法国的首都在哪？"},
  {"role": "assistant", "content": "巴黎。"},
  {"role": "user", "content": "问题：那里有什么景点？"}
]
```

如果模板的 `messages` 中没有 `%p`，数据集消息会替换整个 `messages` 数组，模板里的系统提示词也会被替换。

也可以把上面的请求模板保存为 `template.json`，通过 `@` 引用。

```{code-block} json
:caption: template.json

{
  "model": "%m",
  "messages": [
    {"role": "system", "content": "请简短作答。"},
    {"role": "user", "content": "问题：%p"}
  ],
  "stream": true,
  "skip_special_tokens": false,
  "stop": ["<|im_end|>"],
  "temperature": 0.7,
  "max_tokens": 1024
}
```

```bash
evalscope perf \
  --url 'http://127.0.0.1:8000/v1/chat/completions' \
  --parallel 2 \
  --model 'qwen2.5' \
  --log-every-n-query 10 \
  --read-timeout 120 \
  --connect-timeout 120 \
  --number 20 \
  --max-prompt-length 128000 \
  --min-prompt-length 128 \
  --api openai \
  --query-template @template.json \
  --dataset openqa
```

## 负载模式

### Warmup 预热

在正式压测前发送一批预热请求，消除冷启动影响（如 KV-cache 填充、JIT 编译、连接池初始化等），使性能指标更准确。

预热请求使用与正式压测相同的并发和速率发送，但**不计入性能指标**（延迟、吞吐、百分位等均排除预热数据）。

在闭环（closed-loop）模式下，预热还承担另一项同等重要的职责：吸收压测启动时的瞬时冲击。若不开启预热，最初的 `--parallel` 个请求会在同一时刻被一起放出、打在空载的服务端上，彼此的 prefill 相互排队，测得的 TTFT 在后续压测中不会再复现。开启预热后，这一冲击由预热请求承担，且调度器会把并发槽位**直接交接**给正式请求、中间不排空——每个预热请求完成时恰好放出一个正式请求，而此时服务端已处于繁忙状态。因此正式压测的第一个请求，面对的就已经是满载运行中的服务端。这一点直接决定了分位数是否可信：若不开预热，最初 `--parallel` 个请求偏高的 TTFT 会和后面的正常请求一起参与分位数计算——只要 `--parallel / --number` 超过 1%，`p99` 就完全由这批启动请求决定。

这种交接只在每个并发槽位都被预热请求占满时才成立，因此闭环模式下 `--warmup-num` 应至少取 `--parallel`；取值不足时压测会打印告警并直接指明应填的值。若服务端还需吸收真正的冷启动开销，或你同时关注分位表中的 `max` 一列，可以取更大的值（如 `2 × --parallel`）。

**绝对数量模式**：`--warmup-num` 取 `>= 1` 的整数，表示预热请求的绝对条数。

```bash
evalscope perf \
  --url 'http://127.0.0.1:8000/v1/chat/completions' \
  --parallel 10 \
  --model 'qwen2.5' \
  --number 100 \
  --warmup-num 10 \
  --api openai \
  --dataset openqa \
  --stream
```

上述命令会先发送 10 个预热请求，再发送 100 个正式压测请求，指标仅统计后 100 个请求。

**比例模式**：`--warmup-num` 取 0~1 之间的浮点数，按 `--number` 的比例计算预热数量，适用于 sweep 模式（多轮 `--number` 不同时自动适配）。

```bash
evalscope perf \
  --url 'http://127.0.0.1:8000/v1/chat/completions' \
  --parallel 10 \
  --model 'qwen2.5' \
  --number 100 \
  --warmup-num 0.1 \
  --api openai \
  --dataset openqa \
  --stream
```

`--warmup-num 0.1` 表示预热数量为 `--number` 的 10%，即 `max(1, int(0.1 * 100)) = 10` 个预热请求。

```{note}
**注意事项**

- 预热请求与正式请求使用相同的数据集和请求参数。
- 预热期间会单独显示进度条（`Warmup[...]`），与正式压测进度条（`Processing[...]`）并存。闭环模式下两者会短暂重叠，因为最后几个预热响应会在首批正式请求发出之后才返回。
- `--duration` 以第一个正式请求**真正发出**的时刻为起点计时，预热不会占用计时预算。
- 多轮对话模式下，`--warmup-num` 表示预热的对话数量（与 `--number` 语义一致），预热对话内的所有 turn 均不计入指标。上述关于 `--parallel` 的建议仅适用于闭环单轮压测：开环模式按到达速率节奏发送，多轮模式统计的是对话数而非请求数。
```

### Open-loop 开放环路

Open-loop 模式下，请求按泊松到达调度（由 `--rate` 控制）立即发出，不等待服务端返回，从而模拟真实流量中请求到达与服务时间无关的场景。通过一次命令指定多个速率点，可自动扫描吞吐-延迟曲线。

以下示例在 5、10、20 req/s 三个速率点各发送 500、1000、2000 个请求，观察不同负载下的延迟与吞吐变化：

```bash
evalscope perf \
  --url 'http://127.0.0.1:8000/v1/chat/completions' \
  --model 'qwen2.5' \
  --api openai \
  --dataset openqa \
  --open-loop \
  --rate 5 10 20 \
  --number 500 1000 2000 \
  --max-tokens 1024 \
  --stream
```

```{note}
**注意事项**

- `--rate` 所有值必须 **> 0**；open-loop 模式下不支持 `rate=-1`（无限速）。
- `--number` 与 `--rate` 必须**等长**，每对 `(rate, number)` 对应一轮独立压测。
- `--parallel` 在 open-loop 模式下**被忽略**（内部自动设为 INF），无需手动指定。
- open-loop 并发上限为无穷大，若服务端处理能力不足，在高速率下可能积压大量飞行中的请求，请根据服务端资源合理设置速率上限。
- 本模式与 closed-loop（默认）模式的核心区别：closed-loop 每个 worker 等待响应后再发下一条（背压保护），open-loop 不等待、按调度直接发出（更接近真实流量）。
```

### 生产流量回放

`workload_trace` 数据集把录制的生产流量按**原始到达节奏**回放，贴近真实负载——突发到达、异构请求形状、多模型混合路由，这些是合成数据集（`random`、`openqa` 等）难以复现的。它基于 open-loop 调度，但到达时刻由 trace 里的 `timestamp` 决定，**无需 `--rate`**。

准备一个 JSONL trace 文件（每行一条请求），字段说明见[参数说明 · 生产流量回放](./parameters.md#生产流量回放)：

```json
{"body": {"model": "qwen-plus", "messages": [{"role": "user", "content": "你好"}]}, "timestamp": 1700000000.0, "completion_tokens": 8}
{"body": {"model": "qwen-max", "messages": [{"role": "user", "content": "写一首诗"}]}, "timestamp": 1700000001.5, "request_id": "req-42", "completion_tokens": 16}
```

以下命令用 `--no-test-connection` 跳过额外的探测请求，直接使用文件里指定的模型。请先确认服务支持这些模型名，或使用下方的模型映射。

**基础回放**：按原始时间戳重放整个 trace。

```bash
evalscope perf \
  --dataset workload_trace \
  --no-test-connection \
  --dataset-path trace.jsonl \
  --url http://127.0.0.1:8000/v1/chat/completions \
  --open-loop
```

**混合协议回放**

将以下两行保存为 `mixed.jsonl`。第一行继承全局 Chat 协议，第二行在 0.25 秒后发往 Responses 接口。

```jsonl
{"timestamp":0,"request_id":"c1","body":{"model":"demo","messages":[{"role":"user","content":"Hi"}],"stream":true}}
{"timestamp":0.25,"api":"openai_responses","request_id":"r1","body":{"model":"demo","input":"Hi","stream":false}}
```

```bash
evalscope perf --dataset workload_trace --dataset-path mixed.jsonl \
  --api openai --url http://127.0.0.1:8000/v1 --open-loop --no-test-connection
```

将 `demo` 改成服务端模型名。两种协议共享到达时间线、连接池和配置的 Tokenizer。插件仍会按各自规则补齐缺失的生成参数。顶层 `api` 不进入请求正文。可在 `benchmark_data.db` 的 `result` 表按 `api` 分组，汇总报表仍合并两种协议。

**倍速 + 模型映射**：2× 速率回放，把 trace 里的 `qwen-plus` 映射到本地 `qwen-max`，并按记录的输出长度对齐（需 vLLM 等支持 `ignore_eos`）。

```bash
evalscope perf \
  --dataset workload_trace \
  --no-test-connection \
  --dataset-path trace.jsonl \
  --url http://127.0.0.1:8000/v1/chat/completions \
  --open-loop \
  --dataset-args '{"speed": 2.0, "model_mapping": {"qwen-plus": "qwen-max"}, "match_output_length": true}'
```

用上面的两条记录检查回放效果。第二条请求在第一条之后 0.75 秒发出，两条都发给 `qwen-max`，`max_tokens` 分别为 8 和 16。没有 `completion_tokens` 的记录会沿用原请求的长度设置。

**只回放前 500 条**：用 `--number` 截断。

```bash
evalscope perf \
  --dataset workload_trace \
  --no-test-connection \
  --dataset-path trace.jsonl \
  --url http://127.0.0.1:8000/v1/chat/completions \
  --open-loop \
  --number 500
```

```{note}
**注意事项**

- **仅支持 open-loop**：必须加 `--open-loop`，否则报错。
- **`--model` 可选且不改写 body**：每条请求保留自己的 `model`（多模型路由得以保留）。需要改模型请用 `--dataset-args` 的 `model_override`（全量替换）或 `model_mapping`（按名映射）。
- **`--number` 可选**：不传则回放全部记录，传入则截断到前 N 条。
- **时间戳须单调不减**：支持 epoch 数字或 ISO-8601 字符串；乱序会告警并按时间戳排序。
- 建议用 `--name` 指定有意义的输出目录名（不传 `--model` 时目录名默认取数据集名）。
```

## Embedding 与 Rerank

### Embedding 模型

使用 `openai_embedding` API 模式和 `random_embedding` 数据集进行压测。使用随机数据集时需指定 `tokenizer-path` 用于生成指定长度范围的 query 文本。

```bash
evalscope perf \
  --parallel 2 \
  --number 10 \
  --model 'text-embedding-v4' \
  --url 'https://dashscope.aliyuncs.com/compatible-mode/v1/embeddings' \
  --api-key ${DASHSCOPE_API_KEY} \
  --api openai_embedding \
  --dataset random_embedding \
  --min-prompt-length 256 \
  --max-prompt-length 256 \
  --tokenizer-path 'Qwen/Qwen3-Embedding-0.6B'
```

### Rerank 模型

使用 `openai_rerank` API 模式和 `random_rerank` 数据集进行压测。使用随机数据集时需指定 `tokenizer-path` 用于生成指定长度范围的 query 文本。

可以通过 `extra-args` 指定生成数据的参数：

- `num_documents`：每条 query 对应的文档数量
- `document_length_ratio`：文档长度相对于 query 长度的倍数

```bash
evalscope perf \
  --parallel 2 \
  --number 10 \
  --model 'qwen3-rerank' \
  --url 'https://dashscope.aliyuncs.com/compatible-api/v1/reranks' \
  --api-key ${DASHSCOPE_API_KEY} \
  --api openai_rerank \
  --dataset random_rerank \
  --min-prompt-length 256 \
  --max-prompt-length 256 \
  --tokenizer-path 'Qwen/Qwen3-Embedding-0.6B' \
  --extra-args '{"num_documents": 5, "document_length_ratio": 3}'
```

## 调试请求

使用 `--debug` 选项，我们将输出请求和响应，输出示例如下：

**非 `stream` 模式输出示例**

```text
2024-11-27 11:25:34,161 - evalscope - http_client.py - on_request_start - 116 - DEBUG - Starting request: <TraceRequestStartParams(method='POST', url=URL('http://127.0.0.1:8000/v1/completions'), headers=<CIMultiDict('Content-Type': 'application/json', 'user-agent': 'modelscope_bench', 'Authorization': 'Bearer EMPTY')>)>
2024-11-27 11:25:34,163 - evalscope - http_client.py - on_request_chunk_sent - 128 - DEBUG - Request sent: <method='POST',  url=URL('http://127.0.0.1:8000/v1/completions'), truncated_chunk='{"prompt": "hello", "model": "qwen2.5"}'>
2024-11-27 11:25:38,172 - evalscope - http_client.py - on_response_chunk_received - 140 - DEBUG - Request received: <method='POST',  url=URL('http://127.0.0.1:8000/v1/completions'), truncated_chunk='{"id":"cmpl-a4565eb4fc6b4a5697f38c0adaf9b70b","object":"text_completion","created":1732677934,"model":"qwen2.5","choices":[{"index":0,"text":"，everyone！今天我给您撒个谎哦。 ))\\n\\n今天开心的事。","logprobs":null,"finish_reason":"length","stop_reason":null,"prompt_logprobs":null}],"usage":{"prompt_tokens":1,"total_tokens":17,"completion_tokens":16}}'>
```

**`stream` 模式输出示例**

```text
2024-11-27 20:02:24,760 - evalscope - http_client.py - _handle_stream - 57 - DEBUG - Response recevied: data: {"model":"Qwen2.5-0.5B-Instruct","object":"chat.completion.chunk","choices":[{"index":0,"delta":{"content":"重要的"},"finish_reason":null}],"usage":null}
2024-11-27 20:02:24,803 - evalscope - http_client.py - _handle_stream - 57 - DEBUG - Response recevied: data: {"model":"Qwen2.5-0.5B-Instruct","object":"chat.completion.chunk","choices":[{"index":0,"delta":{"content":""},"finish_reason":null}],"usage":null}
2024-11-27 20:02:24,847 - evalscope - http_client.py - _handle_stream - 57 - DEBUG - Response recevied: data: {"model":"Qwen2.5-0.5B-Instruct","object":"chat.completion.chunk","choices":[{"index":0,"delta":{"content":"，以便"},"finish_reason":null}],"usage":null}
2024-11-27 20:02:24,890 - evalscope - http_client.py - _handle_stream - 57 - DEBUG - Response recevied: data: {"model":"Qwen2.5-0.5B-Instruct","object":"chat.completion.chunk","choices":[{"index":0,"delta":{"content":"及时"},"finish_reason":null}],"usage":null}
2024-11-27 20:02:24,933 - evalscope - http_client.py - _handle_stream - 57 - DEBUG - Response recevied: data: {"model":"Qwen2.5-0.5B-Instruct","object":"chat.completion.chunk","choices":[{"index":0,"delta":{"content":"得到"},"finish_reason":null}],"usage":null}
2024-11-27 20:02:24,976 - evalscope - http_client.py - _handle_stream - 57 - DEBUG - Response recevied: data: {"model":"Qwen2.5-0.5B-Instruct","object":"chat.completion.chunk","choices":[{"index":0,"delta":{"content":"帮助"},"finish_reason":null}],"usage":null}
2024-11-27 20:02:25,023 - evalscope - http_client.py - _handle_stream - 57 - DEBUG - Response recevied: data: {"model":"Qwen2.5-0.5B-Instruct","object":"chat.completion.chunk","choices":[{"index":0,"delta":{"content":"和支持"},"finish_reason":null}],"usage":null}
2024-11-27 20:02:25,066 - evalscope - http_client.py - _handle_stream - 57 - DEBUG - Response recevied: data: {"model":"Qwen2.5-0.5B-Instruct","object":"chat.completion.chunk","choices":[{"index":0,"delta":{"content":""},"finish_reason":null}],"usage":null}
2024-11-27 20:02:25,109 - evalscope - http_client.py - _handle_stream - 57 - DEBUG - Response recevied: data: {"model":"Qwen2.5-0.5B-Instruct","object":"chat.completion.chunk","choices":[{"index":0,"delta":{"content":""},"finish_reason":null}],"usage":null}
2024-11-27 20:02:25,111 - evalscope - http_client.py - _handle_stream - 57 - DEBUG - Response recevied: data: {"model":"Qwen2.5-0.5B-Instruct","object":"chat.completion.chunk","choices":[{"index":0,"delta":{"content":"。<|im_end|>"},"finish_reason":null}],"usage":null}
2024-11-27 20:02:25,113 - evalscope - http_client.py - _handle_stream - 57 - DEBUG - Response recevied: data: {"model":"Qwen2.5-0.5B-Instruct","object":"chat.completion.chunk","choices":[{"index":0,"delta":{},"finish_reason":"stop"}],"usage":{"prompt_tokens":50,"completion_tokens":260,"total_tokens":310}}
2024-11-27 20:02:25,113 - evalscope - http_client.py - _handle_stream - 57 - DEBUG - Response recevied: data: [DONE]
```

## 结果可视化

### WandB

请使用如下命令安装 wandb：

```bash
pip install wandb
```

启动测试前添加如下参数：

```bash
--visualizer wandb
--name 'name_of_wandb_log'
```

![wandb sample](https://modelscope.oss-cn-beijing.aliyuncs.com/resource/wandb_sample.png)

### SwanLab

请使用如下命令安装 SwanLab：

```bash
pip install swanlab
```

启动测试前添加如下参数：

```bash
# 可使用 SWANLAB_PROJ_NAME 环境变量指定项目名称
--visualizer swanlab
--name 'name_of_swanlab_log'
```

![swanlab sample](https://sail-moe.oss-cn-hangzhou.aliyuncs.com/yunlin/images/evalscope/swanlab.png)

### ClearML

请使用如下命令安装 ClearML：

```bash
pip install clearml
```

初始化 ClearML 服务器：

```bash
clearml-init
```

启动测试前添加如下参数：

```bash
# 可使用 CLEARML_PROJECT_NAME 环境变量指定项目名称
--visualizer clearml
--name 'name_of_clearml_task'
```

![clearml sample](https://sail-moe.oss-cn-hangzhou.aliyuncs.com/yunlin/images/evalscope/doc/clearml_vis.jpg)
