<p align="center">
    <br>
    <img src="docs/en/_static/images/evalscope_logo.png" alt="EvalScope"/>
    <br>
</p>

<p align="center">
  <a href="README_zh.md">中文</a> &nbsp; ｜ &nbsp; English &nbsp;
</p>

<p align="center">
<img src="https://img.shields.io/badge/python-%E2%89%A53.11-5be.svg">
<a href="https://badge.fury.io/py/evalscope"><img src="https://badge.fury.io/py/evalscope.svg" alt="PyPI version" height="18"></a>
<a href="https://pypi.org/project/evalscope"><img alt="PyPI - Downloads" src="https://static.pepy.tech/badge/evalscope"></a>
<a href="https://github.com/modelscope/evalscope/pulls"><img src="https://img.shields.io/badge/PR-welcome-55EB99.svg"></a>
<a href="https://github.com/modelscope/evalscope"><img alt="GitHub stars" src="https://img.shields.io/github/stars/modelscope/evalscope?style=flat&logo=github"></a>
<a href='https://evalscope.readthedocs.io/en/latest/?badge=latest'><img src='https://readthedocs.org/projects/evalscope/badge/?version=latest' alt='Documentation Status' /></a>
<a href="https://modelscope.github.io/evalscope/"><img alt="EvalScope Website" src="https://img.shields.io/badge/Website-EvalScope-1D5EFF?style=flat&logo=googlechrome&logoColor=white"></a>
</p>

<p align="center">
<a href="https://evalscope.readthedocs.io/zh-cn/latest/"> 📖  中文文档</a> &nbsp; ｜ &nbsp; <a href="https://evalscope.readthedocs.io/en/latest/"> 📖  English Documentation</a> &nbsp; ｜ &nbsp; <a href="https://modelscope.github.io/evalscope/"> 🌐  Product Website</a>
</p>


> ⭐ If you like this project, please click the "Star" button in the upper right corner to support us. Your support is our motivation to move forward!

## 📝 Introduction

**EvalScope** is an open-source framework from [ModelScope](https://modelscope.cn/) for evaluating language and multimodal models, agents, embedding models, rerankers and image generators.

Compare models on public benchmarks or your own data, inspect which answers changed after training, and measure serving latency and throughput under load. The web dashboard shows individual responses, scores and agent tool calls.

[Quick start](https://evalscope.readthedocs.io/en/latest/get_started/basic_usage.html) · [Benchmarks](https://evalscope.readthedocs.io/en/latest/get_started/supported_dataset/index.html) · [Custom datasets](https://evalscope.readthedocs.io/en/latest/advanced_guides/custom_dataset/index.html) · [Load testing](https://evalscope.readthedocs.io/en/latest/user_guides/stress_test/index.html) · [Agent evaluation](https://evalscope.readthedocs.io/en/latest/user_guides/agent/index.html)

## ✨ Key Features

- **📚 Benchmarks** cover knowledge, reasoning, coding and multimodal understanding with MMLU, GPQA, AIME, HumanEval, MMMU and more.
- **🧩 Model access** supports local checkpoints and OpenAI-compatible services, as well as embedding, reranker and CLIP models for retrieval and image-text matching.
- **🤖 Agent evaluation** lets you give a model tools or evaluate agents such as Claude Code and Codex. Run code in Docker or [E2B sandboxes](https://evalscope.readthedocs.io/en/latest/user_guides/sandbox.html#e2b) and replay tool calls and results.
- **🏢 Business agent evaluation** runs an externally generated eval set against a business Agent's HTTP chat API and scores from the end-state checks its harness returns. See the [usage guide](https://evalscope.readthedocs.io/en/latest/user_guides/project_eval.html).
- **📝 Custom evaluations** let you supply your own data, prompts, answer extraction rules and metrics. Use a judge model to assess open-ended answers.
- **⚡ Load testing** measures latency and throughput for multi-turn conversations or replayed traffic and finds concurrency levels that meet your service targets.
- **📊 Result analysis** lets you compare scores and inspect failed samples alongside the original responses, reference answers and scoring records.
- **⚔️ Arena** compares each candidate’s answer with a baseline on the same question and reports win rates and Elo rankings.
- **🔧 Extensions and integrations** support custom models, benchmarks and metrics, as well as OpenCompass, VLMEvalKit and RAGEval backends.

## 📊 Visualization Preview

The screenshots use simulated data. Click any image to enlarge it.

<table>
  <tr>
    <td align="center" width="50%">
      <a href="https://sail-moe.oss-cn-hangzhou.aliyuncs.com/yunlin/images/evalscope/doc/1_51/comparison-en.webp"><img src="https://sail-moe.oss-cn-hangzhou.aliyuncs.com/yunlin/images/evalscope/doc/1_51/comparison-en.webp" alt="Compare three models across six benchmarks" width="100%"></a>
      <br>Compare three models across six benchmarks
    </td>
    <td align="center" width="50%">
      <a href="https://sail-moe.oss-cn-hangzhou.aliyuncs.com/yunlin/images/evalscope/doc/1_51/dashboard-en.webp"><img src="https://sail-moe.oss-cn-hangzhou.aliyuncs.com/yunlin/images/evalscope/doc/1_51/dashboard-en.webp" alt="Track ARC accuracy over 16 runs" width="100%"></a>
      <br>Track ARC accuracy over 16 runs
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <a href="https://sail-moe.oss-cn-hangzhou.aliyuncs.com/yunlin/images/evalscope/doc/1_51/diagnosis-en.webp"><img src="https://sail-moe.oss-cn-hangzhou.aliyuncs.com/yunlin/images/evalscope/doc/1_51/diagnosis-en.webp" alt="Find a missing tool argument in a failed sample" width="100%"></a>
      <br>Find a missing tool argument in a failed sample
    </td>
    <td align="center" width="50%">
      <a href="https://sail-moe.oss-cn-hangzhou.aliyuncs.com/yunlin/images/evalscope/doc/1_51/trace-en.webp"><img src="https://sail-moe.oss-cn-hangzhou.aliyuncs.com/yunlin/images/evalscope/doc/1_51/trace-en.webp" alt="Inspect tool calls, results and the final answer" width="100%"></a>
      <br>Inspect tool calls, results and the final answer
    </td>
  </tr>
  <tr>
    <td align="center" colspan="2">
      <a href="https://sail-moe.oss-cn-hangzhou.aliyuncs.com/yunlin/images/evalscope/doc/1_51/latency.webp"><img src="https://sail-moe.oss-cn-hangzhou.aliyuncs.com/yunlin/images/evalscope/doc/1_51/latency.webp" alt="Compare request latency and time to first token at different concurrency levels" width="100%"></a>
      <br>Compare request latency and time to first token at different concurrency levels
    </td>
  </tr>
</table>

Follow the [dashboard guide](https://evalscope.readthedocs.io/en/latest/get_started/visualization.html) to load the [sample reports](examples/viz). Select IFEval to compare how `qwen-plus` and `qwen3-max` responded to the same instruction without calling either model. To inspect tool calls, run the [agent trace example](examples/agent/otel_trace_import.py).

## 🎉 What's New

- 🔥 **[2026.12.15]** Added 14 benchmarks, including Terminal-Bench 4.1 and SciCode-Verified, introduced OpenTelemetry agent trace imports, and simplified Web task setup.
- 🔥 **[2026.11.28]** [v1.15.1](https://github.com/modelscope/evalscope/releases/tag/v1.15.1) Added BBEH, HLE-Diamond and Global-MMLU, and improved evaluation diagnostics and performance comparisons.
- 🔥 **[2026.11.12]** Added **E2B remote sandboxes** with support for official E2B and Aliyun Agent Sandbox. Run benchmarks such as SWE-bench Agentic, HumanEval and LiveCodeBench in the cloud without local Docker. See the [sandbox guide](https://evalscope.readthedocs.io/en/latest/user_guides/sandbox.html#e2b).
- 🔥 **[2026.10.09]** Added [System One evaluation](https://evalscope.readthedocs.io/en/latest/user_guides/systemone.html) and support for ANLI, BoolQ, BANKING77, ContractNLI and RewardBench v1.

[View all releases](https://github.com/modelscope/evalscope/releases)

<details><summary>More historical updates</summary>

- 🔥 **[2026.08.24] v1.11.0** Introduced published evaluation versions for reproducible benchmark results; improved report semantics and incomplete-run handling; strengthened multimodal media loading and task-config validation.
- 🔥 **[2026.08.13]** Improved evaluation reports with unified metric semantics and more reliable Agent Trace step grouping and tool-call/result linking.
- 🔥 **[2026.08.10]** Added **AutomationBench**, **JobBench**, **MiniWoB**, **OmniDocBench-v1.6**, **PerceptionBench**, **ScreenSpot-Pro**, **PLawBench**, **PMC-VQA**, **HiPhO**, **LogicVista**, and **CC-OCR-V2** benchmarks.
- 🔥 **[2026.07.21]** Added **Claw-Eval**, **ResearchRubrics**, **Toolathlon** (agent), **TVBench** (video), **WideSearch**, and **PerspectiveGap** benchmarks.
- 🔥 **[2026.07.03]** Added **CharXiv** & **BabyVision** (chart understanding, visual cognition) and **ERQA** & **WorldVQA** (entity-recognition QA with LLM-judge + CoT) multimodal benchmarks.
- 🔥 **[2026.06.23]** Major agent & code evaluation expansion: added **BigCodeBench**, **SWE-bench Multilingual**, **BrowseComp**, **MCP-Atlas**, **GDPval** benchmarks; added **OpenCode** / **OpenHands** runners; refactored adapter architecture with `AudioLanguageAdapter`, unified `FunctionCallAdapter`, and public `run_agent_loop` API.
- 🔥 **[2026.06.16]** Added full-reference **image quality metrics** (SSIM, PSNR, etc.), long-context benchmarks (**LoCoMo QA**, **LongMemEval**), **Caption** & **Maritime-OCR-Bench** benchmarks; perf module now supports unified `--data-source` and parallelized request generation.
- 🔥 **[2026.06.02]** Refactored **RAG evaluation** module: upgraded to MTEB 2.x and RAGAS 0.4.x, with unified Pydantic-based configs. See the [RAGEval guide](https://evalscope.readthedocs.io/en/latest/user_guides/backend/rageval_backend/index.html).
- 🔥 **[2026.05.27]** Added **Trie agentic trace replay** for perf benchmarking: three new dataset plugins (`trie_agentic_coding` / `trie_code_qa` / `trie_office_work`) replay real multi-turn agent traces with per-turn token caps and tool-call latency simulation. Also introduced a `--duration` wall-clock budget for all benchmark modes and a `Turn` dataclass for per-turn overrides.
- 🔥 **[2026.05.27]** Added **Vendor Verifier benchmarks** (`k2_verifier`, `kimi_verifier`, `minimax_verifier`) for validating whether third-party API deployments faithfully reproduce official model behavior, with a shared `FunctionCallAdapter` base class.
- 🔥 **[2026.05.26]** Added the [GAIA](https://evalscope.readthedocs.io/en/latest/third_party/gaia.html) agent benchmark (multi-turn ReAct + `bash` in a Docker sandbox, official rule-based scorer) and generic [MCP server](https://evalscope.readthedocs.io/en/latest/user_guides/agent/native.html#mcp-server-tools) support — any `NativeAgentConfig`-driven benchmark can now plug in stdio / HTTP / SSE MCP servers (`fetch`, web search, GitHub, ...) without per-benchmark wiring.
- 🔥 **[2026.05.22]** Introduced the **External Agent Bridge** mode: evaluate off-the-shelf agent CLIs such as Anthropic's [Claude Code](https://github.com/anthropics/claude-code) and OpenAI's [Codex](https://github.com/openai/codex) directly through EvalScope. The bridge transparently forwards each CLI's LLM traffic (Anthropic Messages / OpenAI Chat / OpenAI Responses, including SSE streaming) to your evaluation model, while recording the full trajectory as an `agent_trace`. Bring-your-own-runner via `@register_runner`. See the [External Agent Bridge guide](https://evalscope.readthedocs.io/en/latest/user_guides/agent/bridge.html).
- 🔥 **[2026.05.19]** Added support for [SWE-bench_Pro](https://evalscope.readthedocs.io/en/latest/third_party/swe_bench_pro.html) and [τ³-bench](https://evalscope.readthedocs.io/en/latest/third_party/tau3_bench.html): SWE-bench_Pro is a more challenging multilingual long-horizon software-engineering benchmark from Scale AI (recommended over the original SWE-bench for less data contamination and broader language coverage; per-instance Docker images are pulled directly from DockerHub, no local image build required); τ³-bench is the v1.0.0 release of the tau-bench family, extending τ²-bench with a new `banking_knowledge` retrieval domain (RAG), 75+ task fixes across existing domains, and pluggable retrieval pipelines (BM25 / embeddings / rerankers / sandbox shell).

- 🔥 **[2026.05.15]** Introduced **Agent Evaluation Mode**: any benchmark based on `DefaultDataAdapter` (GSM8K, AIME, IFEval, etc.) can now be driven through a multi-turn AgentLoop with pluggable strategies (`function_calling` / `react` / `swe_bench_*`), tools (`bash` / `python_exec` / `submit`) and `local` / `docker` environments. Per-sample `agent_trace` is recorded and rendered step-by-step in the dashboard's Predictions tab. See the [Agent Evaluation guide](https://evalscope.readthedocs.io/en/latest/user_guides/agent/native.html) for details.
- 🔥 **[2026.05.08]** Partnered with [LightSeek](https://lightseek.org/) to launch [TokenSpeed](https://lightseek.org/blog/lightseek-tokenspeed.html), a speed-of-light LLM inference engine for agentic workloads. EvalScope provides the SWE-smith benchmarking pipeline — using real coding-agent traces to measure per-GPU throughput (TPM) and per-user latency (TPS) — serving as the official benchmark tool for TokenSpeed performance evaluation. Refer to the [SWE-smith usage guide](https://evalscope.readthedocs.io/en/latest/user_guides/stress_test/multi_turn.html#swe-smith) to get started.

- 🔥 **[2026.05.07]** Replaced the Gradio-based WebUI with a new React + Vite web interface for better performance and user experience.
- 🔥 **[2026.04.23]** Added support for recording performance (perf) metrics during evaluation tasks, enabling simultaneous tracking of model accuracy and inference efficiency metrics such as TTFT, TPOT, and throughput in a single evaluation run.
- 🔥 **[2026.04.17]** Added support for multi-turn conversation performance stress testing, enabling load testing of dialogue-based model services with multi-turn context. Refer to the [usage documentation](https://evalscope.readthedocs.io/en/latest/user_guides/stress_test/examples.html).
- 🔥 **[2026.04.10]** Added support for [TIR-Bench](https://arxiv.org/abs/2511.01833) (Thinking-with-Images Reasoning Benchmark), a multimodal benchmark evaluating agentic visual reasoning capabilities of vision-language models.
- 🔥 **[2026.03.24]** Added support for Agent Skill. Any agent model that supports Skill/Tool calling can use natural language to drive EvalScope for model evaluation, performance benchmarking, and result visualization.
- 🔥 **[2026.03.09]** Added support for evaluation progress tracking and HTML format visualization report generation.
- 🔥 **[2026.03.02]** Added support for Anthropic Claude API evaluation. Use `--eval-type anthropic_api` to evaluate models via Anthropic API service.
- 🔥 **[2026.02.03]** Comprehensive update to dataset documentation, adding data statistics, data samples, usage instructions and more.
- 🔥 **[2026.01.13]** Added support for Embedding and Rerank model service stress testing.
- 🔥 **[2025.12.26]** Added support for Terminal-Bench-2.0, which evaluates AI Agent performance on 89 real-world multi-step terminal tasks.
- 🔥 **[2025.12.18]** Added support for SLA auto-tuning model API services.
- 🔥 **[2025.12.16]** Added support for audio evaluation benchmarks such as Fleurs, LibriSpeech; added support for multilingual code evaluation benchmarks such as MultiplE, MBPP.
- 🔥 **[2025.12.02]** Added support for custom multimodal VQA evaluation; added support for visualizing model service stress testing in ClearML.
- 🔥 **[2025.11.26]** Added support for OpenAI-MRCR, GSM8K-V, MGSM, MicroVQA, IFBench, SciCode benchmarks.
- 🔥 **[2025.11.18]** Added support for custom Function-Call (tool invocation) datasets to test whether models can timely and correctly call tools.
- 🔥 **[2025.11.14]** Added support for SWE-bench_Verified, SWE-bench_Lite, SWE-bench_Verified_mini code evaluation benchmarks.
- 🔥 **[2025.11.12]** Added `pass@k`, `vote@k`, `pass^k` and other metric aggregation methods; added support for multimodal evaluation benchmarks such as A_OKVQA, CMMU, ScienceQA, V*Bench.
- 🔥 **[2025.11.07]** Added support for τ²-bench, an extended and enhanced version of τ-bench that includes a series of code fixes and adds telecom domain troubleshooting scenarios.
- 🔥 **[2025.10.30]** Added support for BFCL-v4, enabling evaluation of agent capabilities including web search and long-term memory.
- 🔥 **[2025.10.27]** Added support for LogiQA, HaluEval, MathQA, MRI-QA, PIQA, QASC, CommonsenseQA and other evaluation benchmarks. Thanks to @[penguinwang96825](https://github.com/penguinwang96825) for the code implementation.
- 🔥 **[2025.10.26]** Added support for Conll-2003, CrossNER, Copious, GeniaNER, HarveyNER, MIT-Movie-Trivia, MIT-Restaurant, OntoNotes5, WNUT2017 and other Named Entity Recognition evaluation benchmarks. Thanks to @[penguinwang96825](https://github.com/penguinwang96825) for the code implementation.
- 🔥 **[2025.10.21]** Optimized sandbox environment usage in code evaluation, supporting both local and remote operation modes.
- 🔥 **[2025.10.20]** Added support for evaluation benchmarks including PolyMath, SimpleVQA, MathVerse, MathVision, AA-LCR; optimized evalscope perf performance to align with vLLM Bench.
- 🔥 **[2025.10.14]** Added support for OCRBench, OCRBench-v2, DocVQA, InfoVQA, ChartQA, and BLINK multimodal image-text evaluation benchmarks.
- 🔥 **[2025.09.22]** Code evaluation benchmarks (HumanEval, LiveCodeBench) now support running in a sandbox environment.
- 🔥 **[2025.09.19]** Added support for multimodal image-text evaluation benchmarks including RealWorldQA, AI2D, MMStar, MMBench, and OmniBench, as well as pure text evaluation benchmarks such as Multi-IF, HealthBench, and AMC.
- 🔥 **[2025.09.05]** Added support for vision-language multimodal model evaluation tasks, such as MathVista and MMMU.
- 🔥 **[2025.09.04]** Added support for image editing task evaluation, including the [GEdit-Bench](https://modelscope.cn/datasets/stepfun-ai/GEdit-Bench) benchmark.
- 🔥 **[2025.08.22]** See the breaking changes in [the v1.0.0 release notes](https://github.com/modelscope/evalscope/releases/tag/v1.0.0).
- 🔥 **[2025.07.18]** The model stress testing now supports randomly generating image-text data for multimodal model evaluation.
- 🔥 **[2025.07.16]** Support for [τ-bench](https://github.com/sierra-research/tau-bench) has been added.
- 🔥 **[2025.07.14]** Support for "Humanity's Last Exam" ([Humanity's-Last-Exam](https://modelscope.cn/datasets/cais/hle)).
- 🔥 **[2025.07.03]** Refactored Arena Mode.
- 🔥 **[2025.06.28]** Optimized custom dataset evaluation; enhanced LLM judge usage.
- 🔥 **[2025.06.19]** Added support for the [BFCL-v3](https://modelscope.cn/datasets/AI-ModelScope/bfcl_v3) benchmark.
- 🔥 **[2025.06.02]** Added support for the Needle-in-a-Haystack test.
- 🔥 **[2025.05.29]** Added support for two long document evaluation benchmarks: DocMath and FRAMES.
- 🔥 **[2025.05.16]** Model service performance stress testing now supports setting various levels of concurrency.
- 🔥 **[2025.05.13]** Added support for the ToolBench-Static dataset, DROP and Winogrande benchmarks.
- 🔥 **[2025.04.29]** Added Qwen3 Evaluation Best Practices.
- 🔥 **[2025.04.27]** Support for text-to-image evaluation.
- 🔥 **[2025.04.10]** Model service stress testing tool now supports the `/v1/completions` endpoint.
- 🔥 **[2025.04.08]** Support for evaluating embedding model services compatible with the OpenAI API has been added.
- 🔥 **[2025.03.27]** Added support for AlpacaEval and ArenaHard evaluation benchmarks.
- 🔥 **[2025.03.20]** The model inference service stress testing now supports generating prompts of specified length using random values.
- 🔥 **[2025.03.13]** Added support for the LiveCodeBench code evaluation benchmark.
- 🔥 **[2025.03.11]** Added support for the SimpleQA and Chinese SimpleQA evaluation benchmarks.
- 🔥 **[2025.03.07]** Added support for the QwQ-32B model evaluation.
- 🔥 **[2025.03.04]** Added support for the SuperGPQA dataset.
- 🔥 **[2025.03.03]** Added support for evaluating the IQ and EQ of models.
- 🔥 **[2025.02.27]** Added support for evaluating the reasoning efficiency of models.
- 🔥 **[2025.02.25]** Added support for MuSR and ProcessBench benchmarks.
- 🔥 **[2025.02.18]** Supports the AIME25 dataset.
- 🔥 **[2025.02.13]** Added support for evaluating DeepSeek distilled models.
- 🔥 **[2025.01.20]** Support for visualizing evaluation results.
- 🔥 **[2025.01.07]** Native backend: Support for model API evaluation.
- 🔥🔥 **[2024.12.31]** Support for adding benchmark evaluations.
- 🔥 **[2024.12.13]** Model evaluation optimization.
- 🔥 **[2024.11.26]** The model inference service performance evaluator has been completely refactored.
- 🔥 **[2024.10.31]** The best practice for evaluating Multimodal-RAG has been updated.
- 🔥 **[2024.10.23]** Supports multimodal RAG evaluation.
- 🔥 **[2024.10.8]** Support for RAG evaluation.
- 🔥 **[2024.09.18]** Documentation added blog module.
- 🔥 **[2024.09.12]** Support for LongWriter evaluation.
- 🔥 **[2024.08.30]** Support for custom dataset evaluations.
- 🔥 **[2024.08.20]** Updated the official documentation.
- 🔥 **[2024.08.09]** Simplified the installation process.
- 🔥 **[2024.07.31]** Important change: The package name `llmuses` has been changed to `evalscope`.
- 🔥 **[2024.07.26]** Support for **VLMEvalKit** as a third-party evaluation framework.
- 🔥 **[2024.06.29]** Support for **OpenCompass** as a third-party evaluation framework.
- 🔥 **[2024.06.13]** EvalScope integrates with SWIFT; Integrated the Agent evaluation dataset ToolBench.

</details>

## 🚀 Quick Start

### Installation

Use Python 3.11 or later.

```bash
pip install evalscope
```

See the [installation guide](https://evalscope.readthedocs.io/en/latest/get_started/installation.html) for source builds and optional dependencies.

Choose one of the three options below. Each evaluates GSM8K and ARC and downloads the datasets on the first run.

### Method 1. Evaluate an online model API

With an OpenAI-compatible service, you do not need a local GPU. This example uses DashScope. Set `DASHSCOPE_API_KEY` to your key first. For another provider, change the model ID, API base URL and key. Your provider may charge for requests.

```bash
export MODEL_NAME='qwen3.8-flash'
export OPENAI_API_BASE_URL='https://dashscope.aliyuncs.com/compatible-mode/v1'
export OPENAI_API_KEY="$DASHSCOPE_API_KEY"

evalscope eval \
  --model "$MODEL_NAME" \
  --api-url "$OPENAI_API_BASE_URL" \
  --api-key "$OPENAI_API_KEY" \
  --eval-type openai_api \
  --datasets gsm8k arc \
  --limit 5
```

### Method 2. Evaluate a local model

Install PyTorch and Accelerate for your hardware first. The first run downloads the model weights from ModelScope. You can also set `--model` to a local directory.

```bash
evalscope eval \
  --model Qwen/Qwen2.5-0.5B-Instruct \
  --datasets gsm8k arc \
  --limit 5
```

### Method 3. Use Python

Set the three environment variables from Method 1, then submit the same evaluation from Python.

```python
import os

from evalscope import TaskConfig, run_task

run_task(TaskConfig(
    model=os.environ['MODEL_NAME'],
    api_url=os.environ['OPENAI_API_BASE_URL'],
    api_key=os.environ['OPENAI_API_KEY'],
    eval_type='openai_api',
    datasets=['gsm8k', 'arc'],
    limit=5,
))
```

You can also configure a run with a [dictionary, YAML or JSON](https://evalscope.readthedocs.io/en/latest/get_started/basic_usage.html).

### Output Results

`--limit 5` selects up to five questions per subset. GSM8K has one subset and ARC has two, for a total of 15 questions. The table shows one local run of Method 2 to illustrate how to read the report.

| Model | Dataset | Metric | Subset | Num | Correct | Score |
| --- | --- | --- | --- | ---: | ---: | ---: |
| Qwen2.5-0.5B-Instruct | ARC | Accuracy ↑ | ARC-Easy | 5 | 3 | 60% |
| Qwen2.5-0.5B-Instruct | ARC | Accuracy ↑ | ARC-Challenge | 5 | 3 | 60% |
| Qwen2.5-0.5B-Instruct | ARC | Accuracy ↑ | OVERALL | 10 | 6 | 60% |
| Qwen2.5-0.5B-Instruct | GSM8K | Accuracy ↑ | main | 5 | 2 | 40% |

The ARC `OVERALL` row combines both subsets. The model answered six of ten ARC questions correctly. Remove `--limit 5` to evaluate the full test sets.

Each run writes to `outputs/<timestamp>/`. Open `reports/report.html` for the summary, `predictions/` for responses and `reviews/` for scoring records. To compare runs in the dashboard, run these commands from the directory containing `outputs`.

```bash
pip install 'evalscope[service]'
evalscope service --host 127.0.0.1 --outputs outputs
```

Open the URL printed in the terminal. The default is [http://127.0.0.1:9000/dashboard](http://127.0.0.1:9000/dashboard).

## 📈 Advanced Usage

### Custom Evaluation Parameters

This GSM8K run uses no few-shot examples, disables sampling and limits each response to 512 output tokens.

```bash
evalscope eval \
  --model Qwen/Qwen2.5-0.5B-Instruct \
  --datasets gsm8k \
  --dataset-args '{"gsm8k": {"few_shot_num": 0}}' \
  --generation-config '{"do_sample": false, "max_tokens": 512}' \
  --limit 5
```

Use `--model-args` for model loading, `--generation-config` for generation settings and `--dataset-args` for dataset-specific options. [All parameters](https://evalscope.readthedocs.io/en/latest/get_started/parameters.html)

### ⚔️ Arena Mode

Collect answers from each model on the same questions. A judge compares each candidate’s answers against a baseline to calculate win rates and Elo rankings. [Arena guide](https://evalscope.readthedocs.io/en/latest/user_guides/arena.html)

```text
# Example win rates
Model           WinRate (%)  CI (%)
------------  -------------  ---------------
qwen2.5-72b            69.3  (-13.3 / +12.2)
qwen2.5-7b             50    (+0.0 / +0.0)
qwen2.5-0.5b            4.7  (-2.5 / +4.4)
```

### 🖊️ Custom Dataset Evaluation

Start with a JSONL file of questions and reference answers. In addition to question answering and multiple choice, you can evaluate multimodal inputs, embeddings, CLIP models and recorded agent traces. [Formats and examples](https://evalscope.readthedocs.io/en/latest/advanced_guides/custom_dataset/index.html)

### More guides

- [LLM as a judge](https://evalscope.readthedocs.io/en/latest/get_started/parameters.html#judge-parameters) — Choose a judge and scoring rules for open-ended answers.
- [Agent evaluation](https://evalscope.readthedocs.io/en/latest/user_guides/agent/index.html) — Configure tools, MCP servers and execution environments, then replay multi-turn tasks.
- [Evaluation diagnostics](https://evalscope.readthedocs.io/en/latest/user_guides/diagnosis.html) — Find failed samples in saved reports and inspect answers, scores and tool calls.
- [Dataset collections](https://evalscope.readthedocs.io/en/latest/advanced_guides/collection/index.html) — Sample from multiple datasets by weight and compute a combined score.
- [Resume and re-score](https://evalscope.readthedocs.io/en/latest/get_started/basic_usage.html) — Resume with `--use-cache`. Add `--rerun-review` to re-score saved responses.
- [System One](https://evalscope.readthedocs.io/en/latest/user_guides/systemone.html) — Inspect choice probabilities and confidence for decision models.

## ⚡ Inference Performance Evaluation Tool

Use `evalscope perf` to measure latency and throughput at different concurrency levels. Reuse the environment variables from Method 1. The load test requires the full endpoint URL, so append `/chat/completions` to the API base URL.

```bash
pip install 'evalscope[perf]'
evalscope perf \
  --model "$MODEL_NAME" \
  --url "${OPENAI_API_BASE_URL%/}/chat/completions" \
  --api-key "$OPENAI_API_KEY" \
  --api openai \
  --parallel 1 4 \
  --number 10 20 \
  --prompt "Explain how a solar eclipse occurs." \
  --max-tokens 128
```

The first round sends 10 requests at concurrency 1. The second sends 20 at concurrency 4. Each round also sends a connection check by default. This example repeats one prompt to check the service and explore the report. API charges may apply.

Check the success rate first, then compare time to first token (TTFT), time per output token after the first (TPOT), inter-token latency (ITL) and throughput. Look for `performance_summary.txt` and `perf_report.html` in the run directory.

For a representative workload, [vary input and output lengths, replay requests](https://evalscope.readthedocs.io/en/latest/user_guides/stress_test/examples.html) or [simulate multi-turn conversations](https://evalscope.readthedocs.io/en/latest/user_guides/stress_test/multi_turn.html). Use [SLA auto-tuning](https://evalscope.readthedocs.io/en/latest/user_guides/stress_test/sla_auto_tune.html) to find the highest concurrency that meets latency and success-rate targets.

In this simulated example, doubling concurrency from 8 to 16 barely changes the number of requests completed per second. See the [load testing guide](https://evalscope.readthedocs.io/en/latest/user_guides/stress_test/quick_start.html) to compare multiple concurrency levels.

<p align="center">
    <a href="https://sail-moe.oss-cn-hangzhou.aliyuncs.com/yunlin/images/evalscope/doc/1_51/throughput.webp"><img src="https://sail-moe.oss-cn-hangzhou.aliyuncs.com/yunlin/images/evalscope/doc/1_51/throughput.webp" alt="Request and token throughput by concurrency level" width="100%"></a>
</p>

## 🧪 Other Evaluation Backends
EvalScope uses the Native backend by default. You can also reuse an existing evaluation workflow with one of the following backends.

- **OpenCompass**: Focuses on text-only evaluation. [📖 Usage Guide](https://evalscope.readthedocs.io/en/latest/user_guides/backend/opencompass_backend.html)
- **VLMEvalKit**: Focuses on multi-modal evaluation. [📖 Usage Guide](https://evalscope.readthedocs.io/en/latest/user_guides/backend/vlmevalkit_backend.html)
- **RAGEval**: Focuses on RAG evaluation, supporting Embedding and Reranker models. [📖 Usage Guide](https://evalscope.readthedocs.io/en/latest/user_guides/backend/rageval_backend/index.html)
- [Third-party tools](https://evalscope.readthedocs.io/en/latest/third_party/index.html) including [ToolBench](https://evalscope.readthedocs.io/en/latest/third_party/toolbench.html).

<details><summary>🏛️ Overall Architecture</summary>

<p align="center">
    <a href="https://sail-moe.oss-cn-hangzhou.aliyuncs.com/yunlin/images/evalscope/doc/1_51/architecture-en.webp"><img src="https://sail-moe.oss-cn-hangzhou.aliyuncs.com/yunlin/images/evalscope/doc/1_51/architecture-en.webp" width="100%" alt="Inputs, execution and results for model evaluation, agent evaluation and load testing"></a>
</p>

1.  **Input Layer**
    - **Model Sources**: API models (OpenAI API), Local models (ModelScope)
    - **Datasets**: Standard evaluation benchmarks (MMLU/GSM8k etc.), Custom data (MCQ/QA)

2.  **Core Functions**
    - **Multi-backend Evaluation**: Native backend, OpenCompass, MTEB, VLMEvalKit, RAGAS
    - **Performance Monitoring**: Supports multiple model service APIs and data formats, tracking TTFT/TPOT and other metrics
    - **Tool Extensions**: Integrates Tool-Bench, Needle-in-a-Haystack, etc.

3.  **Output Layer**
    - **Structured Reports**: Supports JSON, Table, Logs
    - **Visualization Platform**: Supports Web Dashboard, Wandb, SwanLab

</details>


## ❤️ Community & Support

Welcome to join our community to communicate with other developers and get help.

[Discord Group](https://discord.gg/xc66bMxc4h)              |  WeChat Group | DingTalk Group
:-------------------------:|:-------------------------:|:-------------------------:
<img src="docs/asset/discord_qr.png" width="160" height="160">  |  <img src="https://raw.githubusercontent.com/modelscope/ms-swift/main/asset/wechat.png" width="160" height="160"> | <img src="docs/asset/dingding.png" width="160" height="160">

## 👷‍♂️ Contributing

Read the [contribution guidelines](CONTRIBUTING.md) to get started. To add a benchmark, see [the benchmark guide](https://evalscope.readthedocs.io/en/latest/advanced_guides/add_benchmark.html).

Thanks to all developers who have contributed to EvalScope!

<a href="https://github.com/modelscope/evalscope/graphs/contributors" target="_blank">
  <table>
    <tr>
      <th colspan="2">
        <br><img src="https://contrib.rocks/image?repo=modelscope/evalscope"><br><br>
      </th>
    </tr>
  </table>
</a>

## 📚 Citation

If you use EvalScope in your research, please cite our work:
```bibtex
@misc{evalscope_2024,
    title={{EvalScope}: Evaluation Framework for Large Models},
    author={ModelScope Team},
    year={2024},
    url={https://github.com/modelscope/evalscope}
}
```
