# τ³-bench

## 简介

[τ³-bench](https://github.com/sierra-research/tau2-bench/tree/v1.0.0) 在 [τ²-bench](tau2_bench.md) 的三个客服领域之外，新增了银行知识检索任务。你可以更换检索方式，比较 Agent 查阅政策和业务流程后能否解决用户的问题。本页示例只评测文本对话。

支持的评测领域：
- airline：航空公司客服
- retail：零售客服
- telecom：电信客服
- banking_knowledge：银行客服，配套 698 份政策/流程文档（RAG）

## 安装依赖

请使用独立的 Python 3.12 或 3.13 环境。τ² 和 τ³ 使用同一包名 `tau2`，安装一个版本会替换另一个版本。银行知识检索需要 `knowledge` 扩展。即使只评测文本对话，v1.0.0 也会导入语音模块。macOS 用户请先运行 `brew install portaudio`，再安装以下依赖。

```bash
pip install evalscope
pip install "tau2[knowledge] @ git+https://github.com/sierra-research/tau2-bench@v1.0.0"
pip install pyaudio elevenlabs deepgram-sdk websockets jiwer pydub aiohttp scipy
```

```{important}
- 数据集由 evalscope 自动从 ModelScope 拉取（数据集 ID：`evalscope/tau3-bench-data`），并自动设置 TAU2_DATA_DIR。
- 仅支持通过 OpenAI 兼容 API 服务评测被测模型。
```

## 使用方法

先设置环境变量 `DASHSCOPE_API_KEY`。示例用 `qwen-plus` 扮演被测 Agent（`model`）和模拟用户（`extra_params.user_model`）。一个任务可能包含多轮对话，双方的 API 调用都可能产生费用。

`limit=5` 对每个领域分别生效。示例选取 4 个领域，最多评测 20 个任务。只想试跑一个任务时，把 `subset_list` 改为 `['airline']`，并设置 `limit=1`。

```python
import os
from evalscope import TaskConfig, run_task

task_cfg = TaskConfig(
    model='qwen-plus',
    api_url='https://dashscope.aliyuncs.com/compatible-mode/v1',
    api_key=os.environ['DASHSCOPE_API_KEY'],
    eval_type='openai_api',

    datasets=['tau3_bench'],
    dataset_args={
        'tau3_bench': {
            'subset_list': ['airline', 'retail', 'telecom', 'banking_knowledge'],
            'extra_params': {
                'user_model': 'qwen-plus',
                'api_key': os.environ['DASHSCOPE_API_KEY'],
                'api_base': 'https://dashscope.aliyuncs.com/compatible-mode/v1',
                'generation_config': {
                    'temperature': 0.7,
                },
                'max_steps': 100,
                # 仅 banking_knowledge 使用，其他领域忽略：
                'retrieval_config': 'bm25',
                'retrieval_config_kwargs': {},
            }
        }
    },

    eval_batch_size=5,
    limit=5,
    generation_config={'temperature': 0.6},
)

run_task(task_cfg)
```

## 最大执行步数

`max_steps` 限制每个任务中 Tau2 agent/simulation 的最大执行步数，并会透传给 `tau2.run.run_task(max_steps=...)`。所有领域的默认值均为 `100`。调大该值可为较长任务提供更多完成机会，但会增加评测耗时和模型调用成本。

## 检索配置（banking_knowledge）

`retrieval_config` 通过 `extra_params` 传入，控制 agent 如何访问 698 份知识库文档。该字段会原样转发给 `tau2.run.run_task(retrieval_config=...)`。

| 配置 | agent 拿到的工具 | 额外依赖 |
|---|---|---|
| `no_knowledge` | 无 | 无（离线） |
| `full_kb` | 无（整个 KB 塞进 prompt） | 无 |
| `golden_retrieval` | 无（gold docs 塞进 prompt） | 无 |
| `grep_only` | `grep` | 无 |
| `bm25`（默认） | `KB_search`（BM25 稀疏检索） | `rank-bm25`（在 `[knowledge]` extra 内） |
| `openai_embeddings` | `KB_search`（OpenAI 稠密向量） | `OPENAI_API_KEY` |
| `qwen_embeddings` | `KB_search`（OpenRouter/Qwen 稠密向量） | `OPENROUTER_API_KEY` |
| `*_reranker` | 增加 LLM reranker | 还需 `OPENAI_API_KEY` |
| `*_grep` | 增加 `grep` 工具 | 同基础配置 |
| `terminal_use` / `terminal_use_write` | 沙箱 `shell` | npm `@anthropic-ai/sandbox-runtime` + ripgrep（Linux 还要 bwrap、socat） |
| `alltools` / `alltools-qwen` | BM25 + 稠密 + shell | 上述各项依赖叠加 |

完整矩阵见上游 README：https://github.com/sierra-research/tau2-bench/blob/v1.0.0/src/tau2/knowledge/README.md

## 提示

- 使用 gpt-4.1 作为用户模拟模型时设置：
  - `extra_params.user_model='gpt-4.1-2025-04-14'`
  - `extra_params.api_base='https://api.openai.com/v1'`
  - `extra_params.api_key=<OPENAI_API_KEY>`
- 仅评测 airline/retail/telecom 时，从 `subset_list` 移除 `banking_knowledge` 即可避免拉取检索相关依赖。

## 评测流程

1. 任务初始化：为代理提供领域工具与策略
2. 用户模拟：用户模型按场景产生请求
3. 代理响应：被测模型生成带工具调用的响应
4. 多轮交互直至任务完成或失败
5. 由任务环境返回奖励，EvalScope 用它计算任务得分。

## 指标说明

**Pass^1** 衡量一次尝试完成任务的概率。一次尝试可以包含多轮对话。每个任务只跑一次时，Pass^1 就是成功任务数除以计分任务数。

设置 `repeats=3` 后，EvalScope 先计算每个任务的成功率，再对任务取平均。例如，同一任务第一次失败、后两次成功，该任务的 Pass^1 是 2/3。

**Pass^k** 衡量同一任务尝试 k 次都成功的概率。在上面的例子中，Pass^3 是 0。Pass@k 则衡量 k 次尝试中至少成功一次的概率，同一例子中 Pass@3 是 1。
