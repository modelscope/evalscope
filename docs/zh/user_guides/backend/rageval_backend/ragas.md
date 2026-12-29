(ragas)=

# RAGAS RAG 评测

[RAGAS](https://github.com/explodinggradients/ragas)（Retrieval Augmented Generation Assessment）是一个专门评测检索增强生成（RAG）系统性能的框架。核心评测指标包括：

| 指标 | 含义 |
|------|------|
| Faithfulness（忠实性） | 生成答案是否基于检索到的上下文，无虚构内容 |
| AnswerRelevancy（答案相关性） | 生成答案是否直接回应了用户问题 |
| ContextPrecision（上下文精准度） | 有助于回答问题的检索片段是否排在前面 |
| ContextRecall（上下文召回率） | 回答所需信息是否被完整检索到 |
| AnswerCorrectness（答案正确性） | 生成答案与标准答案的一致程度 |

此外，RAGAS 还支持自动从文档生成测试数据集，以及多模态图文 RAG 评测。

## 环境准备

```shell
pip install -U 'evalscope[rag]'
```

## 场景一：用现有数据集评测 RAG（Quick Start）

> 适用于：已有 question/answer/context 数据，想快速评测 RAG 系统质量。

### 数据格式

评测数据为 JSON 文件，每条记录包含以下字段：

| 字段 | 说明 |
|------|------|
| `user_input` | 用户问题 |
| `response` | RAG 系统生成的答案 |
| `retrieved_contexts` | 检索到的上下文列表 |
| `reference` | 标准答案（ground truth） |

创建 `outputs/` 目录，将下面的 JSON 数组保存为 `outputs/rag_predictions.json`。示例需要在 `http://127.0.0.1:8000/v1` 提供兼容 OpenAI 的裁判服务。请按实际服务修改模型名、地址和密钥。本例用两个文本指标检查回答和证据。裁判服务需支持结构化输出。这里用 `EMPTY` 表示本地服务无需认证。当前版本要求填写 `embeddings`，这两个指标不会请求嵌入服务。如需增加 `AnswerRelevancy` 或 `AnswerCorrectness`，请先配置可用的嵌入模型。

```json
[
    {
        "user_input": "第一届奥运会是什么时候举行的？",
        "retrieved_contexts": [
            "第一届现代奥运会于1896年4月6日到4月15日在希腊雅典举行。"
        ],
        "response": "第一届现代奥运会于1896年4月6日举行。",
        "reference": "第一届现代奥运会于1896年4月6日在希腊雅典开幕。"
    }
]
```

### 配置与运行

```python
from evalscope.run import run_task

eval_task_cfg = {
    "eval_backend": "RAGEval",
    "eval_config": {
        "tool": "RAGAS",
        "eval": {
            "testset_file": "outputs/rag_predictions.json",
            "critic_llm": {
                "model_name": "Qwen/Qwen2.5-72B-Instruct-GPTQ-Int4",
                "api_base": "http://127.0.0.1:8000/v1",
                "api_key": "EMPTY",
            },
            "embeddings": {
                "provider": "openai",
                "model_name_or_path": "text-embedding-3-small",
                "api_base": "http://127.0.0.1:8000/v1",
                "api_key": "EMPTY",
            },
            "metrics": ["Faithfulness", "ContextPrecision"],
            "raise_exceptions": True,
            "language": "chinese",
        },
    },
}

run_task(task_cfg=eval_task_cfg)
```

### 结果解读

在 `outputs/rag_predictions_score.json` 里逐题核对回答、检索片段和各项得分。日志给出每项指标的均值。忠实度低时先检查回答有无检索依据，上下文精确率低时检查有用片段是否排在前面。

### 该场景关键参数

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `testset_file` | `str` | - | 评测数据集文件路径 |
| `critic_llm` | `dict` | - | 评测用 LLM 配置（详见参数参考） |
| `embeddings` | `dict` | - | 嵌入模型配置（详见参数参考） |
| `metrics` | `List[str]` | `["answer_relevancy", "faithfulness"]` | 评测指标列表 |
| `language` | `str` | `"english"` | 语言设置，中文评测设为 `"chinese"` |
| `batch_size` | `Optional[int]` | `None` | 批量大小 |

## 场景二：自动生成测试数据集

> 适用于：没有现成的评测数据，想从已有文档自动生成 question/answer/context 测试集。

```{figure} https://sail-moe.oss-cn-hangzhou.aliyuncs.com/yunlin/images/evalscope/doc/guides/20261225-578f5df9/rag/qa-generation.webp
:alt: RAGAS 从文档生成问题并验证问答对的流程

RAGAS 采用进化生成范式，受 [Evol-Instruct](https://arxiv.org/abs/2304.12244) 启发，从文档中系统性地构建不同特征的问题（推理、条件、多上下文等），确保评测覆盖全面。
```

### 准备文档

将待生成测试数据的源文档准备好（支持 markdown、txt 等格式）。文档内容应足够丰富（建议 > 100 tokens），否则可能报错。

### 配置与运行

```python
from evalscope.run import run_task

generate_testset_task_cfg = {
    "eval_backend": "RAGEval",
    "eval_config": {
        "tool": "RAGAS",
        "testset_generation": {
            "docs": ["README_zh.md"],
            "test_size": 10,
            "output_file": "outputs/testset.json",
            "generator_llm": {
                "model_name": "Qwen/Qwen2.5-72B-Instruct-GPTQ-Int4",
                "api_base": "http://127.0.0.1:8000/v1",
                "api_key": "EMPTY",
            },
            "embeddings": {
                "model_name_or_path": "AI-ModelScope/m3e-base",
            },
            "language": "chinese",
        },
    },
}

run_task(task_cfg=generate_testset_task_cfg)
```

生成器会写出两份文件。请按评测目的选择输入。

- `outputs/testset.json` 保存生成的问题、参考上下文和参考答案。评测自己的 RAG 系统时，把每条 `user_input` 交给它，保留 `reference`，把实际检索到的片段写入 `retrieved_contexts`，把实际回答写入 `response`。按场景一的格式保存为 `outputs/rag_predictions.json` 后再评分。
- `outputs/testset_with_answer.json` 使用参考上下文和生成器给出的回答。只想检查评分流程时，可将场景一的 `testset_file` 指向它。所得分数不能代表你的检索和回答质量。

评分前请抽查输入。直接用原始题集评分时，缺少的回答和检索内容会被当成空值。

### 该场景关键参数

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `docs` | `List[str]` | - | 源文档路径列表 |
| `test_size` | `int` | `10` | 生成测试集的条目数 |
| `output_file` | `str` | `"outputs/testset.json"` | 生成数据集的输出路径 |
| `generator_llm` | `dict` | - | 生成器 LLM 配置（详见参数参考） |
| `embeddings` | `dict` | - | 嵌入模型配置（详见参数参考） |
| `language` | `str` | `"english"` | 语言设置，如 `"chinese"` |

### 故障排除

**LLM 输出格式错误**

````{note}
生成中断时，先查看第一条报错。例如：
```
ragas.testset.transforms.engine - ERROR - unable to apply transformation: 'Generation' object has no attribute 'message'
```
先核对 RAGAS、LangChain 和模型接口的返回格式是否兼容。此错误只表示缺少预期字段，不能据此推断模型规模不足。
````

**文档过短**

````{tip}
若出现以下错误，说明 `unstructured` 库处理文档时内容不足：
```
ValueError: Documents appears to be too short (ie 100 tokens or less). Please provide longer documents.
```
解决方案：确保源文档内容充足，或将文档预处理为纯 txt 格式后重试。
````

## 场景三：多模态图文 RAG 评测

### 数据格式

每条记录都需要问题、实际回答和这次检索到的图片。只在本地保存了图片路径时，请先把图片转成带媒体类型的 data URI，以便远程裁判读取。

### 配置与运行

按[多模态 RAG 评测示例](../../../blog/RAG/multimodal_RAG.md)配置视觉裁判。`MultiModalFaithfulness` 检查回答是否有图文依据，`MultiModalRelevance` 检查回答能否结合检索内容回答问题。

### 该场景注意事项

在 Ragas 0.4.4 中，通过 EvalScope 默认的 `InstructorLLM` 运行这两个指标会报 `unexpected keyword argument 'n'`。上面的示例直接向指标传入 `ChatOpenAI`。下面的配置参考适用于文本评测。

## 完整参数参考

### 通用配置

```text
task_cfg = {
    "eval_backend": "RAGEval",       # 固定值
    "eval_config": {
        "tool": "RAGAS",             # 固定值
        "eval": { ... },             # 评测配置（场景一）
        "testset_generation": { ... } # 数据生成配置（场景二）
    },
}
```

### eval 参数（`RAGASEvalConfig`）

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `testset_file` | `str` | - | 评测数据集文件路径 |
| `critic_llm` | `dict` | - | 评测 LLM 配置（见 LLM 配置表） |
| `embeddings` | `dict` | - | 嵌入模型配置（见 Embedding 配置表） |
| `metrics` | `List[str]` | `["answer_relevancy", "faithfulness"]` | 评测指标，参考 [metrics 列表](https://docs.ragas.io/en/latest/concepts/metrics/index.html) |
| `language` | `str` | `"english"` | 语言设置 |
| `batch_size` | `Optional[int]` | `None` | 批量大小 |
| `raise_exceptions` | `bool` | `False` | 是否抛出异常 |

### testset_generation 参数（`RAGASTestsetConfig`）

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `docs` | `List[str]` | - | 源文档路径列表 |
| `test_size` | `int` | `10` | 生成测试集大小 |
| `output_file` | `str` | `"outputs/testset.json"` | 输出文件路径 |
| `generator_llm` | `dict` | - | 生成器 LLM 配置（见 LLM 配置表） |
| `embeddings` | `dict` | - | 嵌入模型配置（见 Embedding 配置表） |
| `language` | `str` | `"english"` | 语言设置 |

### generator_llm / critic_llm 参数（`RAGASLLMConfig`）

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `model_name` | `str` | - | 模型名称，如 `"Qwen/Qwen2.5-72B-Instruct-GPTQ-Int4"` |
| `provider` | `str` | `"openai"` | 提供商 |
| `api_base` | `Optional[str]` | `None` | API 地址，如 `"http://127.0.0.1:8000/v1"` |
| `api_key` | `Optional[str]` | `None` | API 密钥 |
| `temperature` | `float` | `0.0` | 生成温度 |
| `max_tokens` | `Optional[int]` | `None` | 最大 token 数 |

### embeddings 参数（`RAGASEmbeddingConfig`）

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `model_name_or_path` | `str` | - | 模型名称或路径，如 `"AI-ModelScope/m3e-base"` |
| `provider` | `str` | `"huggingface"` | 提供商 |
| `api_base` | `Optional[str]` | `None` | API 地址（使用 API embedding 时） |
| `api_key` | `Optional[str]` | `None` | API 密钥 |

## 常见问题

### LLM 报错 / API 超时

- 确保 LLM 服务已正常启动，`api_base` 地址可访问。
- 若使用本地模型（如 vLLM 部署），确认模型已完成加载。
- 超时问题可尝试增加客户端超时时间或减少 `batch_size`。

### 指标含义详解

| 指标 | 评测维度 | 是否需要 reference |
|------|----------|-------------------|
| `Faithfulness` | 答案是否忠于上下文（无幻觉） | 否 |
| `AnswerRelevancy` | 答案是否与问题相关 | 否 |
| `ContextPrecision` | 有助于回答问题的检索片段是否排在前面 | 是 |
| `ContextRecall` | 回答所需信息的检索完整度 | 是 |
| `AnswerCorrectness` | 答案与标准答案的一致性 | 是 |
| `MultiModalFaithfulness` | 多模态答案是否忠于图文上下文 | 否 |
| `MultiModalRelevance` | 多模态答案是否与问题相关 | 否 |

### 模型选择建议

- **评测模型（critic_llm）**：先用已知正确和缺乏依据的回答各试一条，核对返回格式和评分依据。
- **生成模型（generator_llm）**：抽查生成的问题是否能从原文得到答案，检查参考答案和上下文是否对应。
- **嵌入模型（embeddings）**：可使用轻量模型如 `AI-ModelScope/m3e-base` 或 `AI-ModelScope/bge-large-zh`。
