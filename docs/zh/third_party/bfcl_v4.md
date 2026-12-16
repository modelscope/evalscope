# BFCL-v4

## 简介

BFCL-v4 测试模型能否选择合适的函数、填对参数，并在多轮任务中利用搜索和记忆完成目标。首次接入模型时，先用一个 Python 函数调用检查服务是否能返回有效的工具调用。

[Web Search 博客](https://gorilla.cs.berkeley.edu/blogs/15_bfcl_v4_web_search.html) · [Memory 博客](https://gorilla.cs.berkeley.edu/blogs/16_bfcl_v4_memory.html)

## 安装依赖

```bash
pip install 'evalscope[bfcl]'
```

评测版本 `v1.2` 使用 `bfcl-eval==2026.3.23`。从旧评测版本升级时请使用新的输出目录。从源码安装时，运行 `pip install -e '.[bfcl]'` 更新依赖。在共享机器上，将 `BFCL_PROJECT_ROOT` 指向仅当前账号可写的目录，供上游包创建文件锁。

## 使用方法

示例使用 DashScope 的 `qwen3.8-flash`。先设置 `DASHSCOPE_API_KEY`。如果使用本地模型，请先启动兼容 OpenAI 的 API 服务，并替换模型名、地址和密钥。单题示例无需 SerpAPI 或记忆模型。

```python
import os
from evalscope import TaskConfig, run_task

task_cfg = TaskConfig(
    model='qwen3.8-flash',
    api_url='https://dashscope.aliyuncs.com/compatible-mode/v1',
    api_key=os.environ['DASHSCOPE_API_KEY'],
    datasets=['bfcl_v4'],
    dataset_args={
        'bfcl_v4': {
            'subset_list': ['simple_python'],
            'extra_params': {'is_fc_model': True, 'underscore_to_dot': True},
        }
    },
    generation_config={'temperature': 0, 'timeout': 60, 'extra_body': {'enable_thinking': False}},
    eval_batch_size=1,
    limit=1,
)
run_task(task_cfg=task_cfg)
```

在报告中查看 `simple_python` 的准确率。单题得 1 表示本次调用通过检查。得 0 时，先查看 `outputs/<timestamp>/reviews/` 中的错误说明。服务不接受带点的函数名时保持 `underscore_to_dot=True`。模型只支持文本输出时，改用 `is_fc_model=False`，由提示词引导生成调用。

### 选择更多子集

`limit` 对每个子集分别生效。只测基本调用和并行调用时，可将 `subset_list` 改为 `['simple_python', 'parallel']`。下面列出全部 22 个子集，供选择时参考。


```text
SUBSET_LIST = [
    # Non-Live Function Calling
    'simple_python',
    'simple_java',
    'simple_javascript',
    'multiple',
    'parallel',
    'parallel_multiple',
    # Live Function Calling
    'live_simple',
    'live_multiple',
    'live_parallel',
    'live_parallel_multiple',
    # Relevance
    'irrelevance',
    'live_irrelevance',
    'live_relevance', # not counted in final score
    # Multi Turn
    'multi_turn_base',
    'multi_turn_miss_func',
    'multi_turn_miss_param',
    'multi_turn_long_context',
    # Web Search
    'web_search_base',
    'web_search_no_snippet',
    # Memory
    'memory_kv',
    'memory_vector',
    'memory_rec_sum'
]
```

![bfcl_v4](https://sail-moe.oss-cn-hangzhou.aliyuncs.com/yunlin/images/evalscope/doc/third_party/bfcl_v4.jpg)

完整评测需要移除 `subset_list` 和 `limit`。开始前请确认以下条件。

- 网络搜索任务需要有效且额度充足的 [SerpAPI](https://serpapi.com/dashboard) 密钥 `SERPAPI_API_KEY`。没有密钥时，请显式指定 `subset_list` 并排除 `web_search_base` 和 `web_search_no_snippet`。这两个子集默认都会入选，未配置密钥会使搜索调用失败，两个子集均计零分。
- 评测记忆任务前，会先填充入选样本所依赖的场景。如果快照为空，请检查写入记忆的工具调用是否成功，并确认 FC 模式下服务端返回了结构化工具调用。
- `memory_vector` 首次运行时会从 Hugging Face Hub 下载嵌入模型。

`Overall Score = (Agentic × 40%) + (Multi-Turn × 30%) + (Live × 10%) + (Non-Live × 10%) + (Hallucination × 10%)`

`live_relevance` 不计入总分。只运行部分子集时，请报告子集名称和样本数，避免与全量成绩直接比较。续跑同一版本时可设置 `use_cache` 为上次的输出目录。
