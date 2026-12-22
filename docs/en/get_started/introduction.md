# Introduction

[EvalScope](https://github.com/modelscope/evalscope) is a model evaluation framework from ModelScope. Compare models on the same questions, inspect individual answers and scores, or measure how latency changes as more users send requests.

Follow the [quick start](basic_usage.md) to run five math problems against an OpenAI-compatible service or a local model. Use this small run to check that the model responds and EvalScope saves the results.

## Overall Architecture

![Inputs, execution and results for model evaluation, agent evaluation and load testing](https://sail-moe.oss-cn-hangzhou.aliyuncs.com/yunlin/images/evalscope/doc/1_51/architecture-en.webp)

1. **Choose a model and data.** Connect an API or load local weights. Select a [built-in dataset](supported_dataset/index.md) or [prepare your own samples](../advanced_guides/custom_dataset/index.md).
2. **Run an evaluation.** Task rules or a judge model score the answers. A [load test](../user_guides/stress_test/index.md) measures request success rate, time to first token (TTFT), average time per output token after the first (TPOT), and throughput.
3. **Read the results.** Check the terminal summary or [open the dashboard](visualization.md#installation-and-startup) to inspect samples, compare models or analyze load tests.

## Framework Features

- **Language models.** Test math reasoning with GSM8K or subject knowledge with MMLU, CMMLU and C-Eval. For open-ended answers, use [Arena](../user_guides/arena.md) to compare each candidate’s answers against a baseline.
- **Multimodal models.** Choose image, video or audio tasks from the [multimodal dataset list](supported_dataset/vlm.md). For example, use OCRBench to test text recognition.
- **Retrieval and image-text matching.** Use [RAGEval](../user_guides/backend/rageval_backend/index.md) to evaluate embedding, reranker and CLIP models.
- **Image generation and editing.** Use [AIGC evaluation](../user_guides/aigc/index.md) to check whether an image matches a text prompt or an edited image follows the requested changes.
- **Existing workflows.** Use [backends such as OpenCompass and VLMEvalKit](../user_guides/backend/index.md) or [run evaluations](../best_practice/swift_integration.md) from [ms-swift](https://github.com/modelscope/ms-swift).
