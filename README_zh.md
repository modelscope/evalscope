<p align="center">
    <br>
    <img src="docs/en/_static/images/evalscope_logo.png" alt="EvalScope"/>
    <br>
</p>

<p align="center">
  中文 &nbsp; ｜ &nbsp; <a href="README.md">English</a> &nbsp;
</p>

<p align="center">
<img src="https://img.shields.io/badge/python-%E2%89%A53.11-5be.svg">
<a href="https://badge.fury.io/py/evalscope"><img src="https://badge.fury.io/py/evalscope.svg" alt="PyPI version" height="18"></a>
<a href="https://pypi.org/project/evalscope"><img alt="PyPI - Downloads" src="https://static.pepy.tech/badge/evalscope"></a>
<a href="https://github.com/modelscope/evalscope/pulls"><img src="https://img.shields.io/badge/PR-welcome-55EB99.svg"></a>
<a href="https://github.com/modelscope/evalscope"><img alt="GitHub stars" src="https://img.shields.io/github/stars/modelscope/evalscope?style=flat&logo=github"></a>
<a href='https://evalscope.readthedocs.io/zh-cn/latest/?badge=latest'><img src='https://readthedocs.org/projects/evalscope/badge/?version=latest' alt='Documentation Status' /></a>
<a href="https://modelscope.github.io/evalscope/zh/"><img alt="EvalScope 产品官网" src="https://img.shields.io/badge/Website-EvalScope-1D5EFF?style=flat&logo=googlechrome&logoColor=white"></a>
</p>

<p align="center">
<a href="https://evalscope.readthedocs.io/zh-cn/latest/"> 📖  中文文档</a> &nbsp; ｜ &nbsp; <a href="https://evalscope.readthedocs.io/en/latest/"> 📖  English Documentation</a> &nbsp; ｜ &nbsp; <a href="https://modelscope.github.io/evalscope/zh/"> 🌐  产品官网</a>
</p>


> ⭐ 如果你喜欢这个项目，请点击右上角的 "Star" 按钮支持我们。你的支持是我们前进的动力！

## 📝 简介

**EvalScope** 是[魔搭社区](https://modelscope.cn/)开源的模型评测与性能测试框架，支持大语言模型、多模态模型、Agent、Embedding、Reranker 和图像生成模型等。

你可以在公开基准或自己的业务数据上比较候选模型，检查训练前后哪些题目的回答发生了变化，也可以测试推理服务在不同并发下的延迟和吞吐量。评测完成后，在 Web Dashboard 中查看逐题回答、评分依据和 Agent 工具调用记录。

[快速开始](https://evalscope.readthedocs.io/zh-cn/latest/get_started/basic_usage.html) · [支持的评测集](https://evalscope.readthedocs.io/zh-cn/latest/get_started/supported_dataset/index.html) · [自定义评测](https://evalscope.readthedocs.io/zh-cn/latest/advanced_guides/custom_dataset/index.html) · [性能测试](https://evalscope.readthedocs.io/zh-cn/latest/user_guides/stress_test/index.html) · [Agent 评测](https://evalscope.readthedocs.io/zh-cn/latest/user_guides/agent/index.html)

## ✨ 主要特性

- **📚 评测基准**　用 MMLU、GPQA、AIME、HumanEval、MMMU 等评测知识问答、数学推理、代码生成和多模态理解能力。
- **🧩 模型接入**　加载本地权重或连接兼容 OpenAI 的模型服务。检索和图文匹配任务还支持 Embedding、Reranker 和 CLIP 模型。
- **🤖 Agent 评测**　给模型配置工具，或直接评测 Claude Code、Codex 等 Agent。可在 Docker 或 [E2B 沙箱](https://evalscope.readthedocs.io/zh-cn/latest/user_guides/sandbox.html#e2b)中运行代码，回放每一步的工具调用和返回结果。
- **🏢 业务 Agent 评测**　运行外部生成的评测集，调用业务 Agent 的 HTTP 接口，并按 harness 返回的终态检查计分。参见[使用指南](https://evalscope.readthedocs.io/zh-cn/latest/user_guides/project_eval.html)。
- **📝 自定义评测**　使用自己的数据，配置提示词、答案提取规则和评分指标，也可以让裁判模型评估开放式回答。
- **⚡ 推理性能测试**　模拟多轮对话或回放实际请求，测量延迟和吞吐量，寻找满足服务质量要求的并发数。
- **📊 结果分析**　在仪表盘中比较模型得分，打开未通过的样本，核对原始回答、参考答案和评分记录。
- **⚔️ 竞技场**　对比候选模型和基线模型对同一问题的回答，计算胜率和 Elo 排名。
- **🔧 扩展与集成**　接入新的模型、评测集和指标，或使用 OpenCompass、VLMEvalKit、RAGEval 等评测后端。

## 📊 可视化效果展示

以下截图使用模拟数据。点击图片可查看大图。

<table>
  <tr>
    <td align="center" width="50%">
      <a href="https://sail-moe.oss-cn-hangzhou.aliyuncs.com/yunlin/images/evalscope/doc/1_51/comparison-zh.webp"><img src="https://sail-moe.oss-cn-hangzhou.aliyuncs.com/yunlin/images/evalscope/doc/1_51/comparison-zh.webp" alt="对比三个模型在六个评测集上的得分" width="100%"></a>
      <br>对比三个模型在六个评测集上的得分
    </td>
    <td align="center" width="50%">
      <a href="https://sail-moe.oss-cn-hangzhou.aliyuncs.com/yunlin/images/evalscope/doc/1_51/dashboard-zh.webp"><img src="https://sail-moe.oss-cn-hangzhou.aliyuncs.com/yunlin/images/evalscope/doc/1_51/dashboard-zh.webp" alt="查看同一模型在 ARC 上的 16 次评测结果" width="100%"></a>
      <br>查看同一模型在 ARC 上的 16 次评测结果
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <a href="https://sail-moe.oss-cn-hangzhou.aliyuncs.com/yunlin/images/evalscope/doc/1_51/diagnosis-zh.webp"><img src="https://sail-moe.oss-cn-hangzhou.aliyuncs.com/yunlin/images/evalscope/doc/1_51/diagnosis-zh.webp" alt="定位失败样本中缺失的工具参数" width="100%"></a>
      <br>定位失败样本中缺失的工具参数
    </td>
    <td align="center" width="50%">
      <a href="https://sail-moe.oss-cn-hangzhou.aliyuncs.com/yunlin/images/evalscope/doc/1_51/trace-zh.webp"><img src="https://sail-moe.oss-cn-hangzhou.aliyuncs.com/yunlin/images/evalscope/doc/1_51/trace-zh.webp" alt="查看 Agent 的调用顺序、工具返回值和最终回答" width="100%"></a>
      <br>查看 Agent 的调用顺序、工具返回值和最终回答
    </td>
  </tr>
  <tr>
    <td align="center" colspan="2">
      <a href="https://sail-moe.oss-cn-hangzhou.aliyuncs.com/yunlin/images/evalscope/doc/1_51/latency.webp"><img src="https://sail-moe.oss-cn-hangzhou.aliyuncs.com/yunlin/images/evalscope/doc/1_51/latency.webp" alt="对比不同并发下的请求延迟和首个 Token 延迟" width="100%"></a>
      <br>对比不同并发下的请求延迟和首个 Token 延迟
    </td>
  </tr>
</table>

按[可视化指南](https://evalscope.readthedocs.io/zh-cn/latest/get_started/visualization.html)加载仓库中的[示例报告](examples/viz)，选择 IFEval，即可比较 `qwen-plus` 和 `qwen3-max` 对同一条指令的回答，无需调用模型。要查看工具调用过程，可运行 [Agent 轨迹示例](examples/agent/otel_trace_import.py)。

## 🎉 内容更新

- 🔥 **[2026.12.15]** 新增 Terminal-Bench 4.1、SciCode-Verified 等 14 个评测基准，支持导入 OpenTelemetry Agent 轨迹，并简化 Web 任务配置。
- 🔥 **[2026.11.28]** [v1.15.1](https://github.com/modelscope/evalscope/releases/tag/v1.15.1) 新增 BBEH、HLE-Diamond、Global-MMLU 等基准，改进评测诊断和压测结果对比。
- 🔥 **[2026.11.12]** 新增 **E2B 远端沙箱**，支持官方 E2B 和阿里云 Agent Sandbox。SWE-bench Agentic、HumanEval、LiveCodeBench 等基准可在云端运行，本机无需安装 Docker。详见[沙箱使用指南](https://evalscope.readthedocs.io/zh-cn/latest/user_guides/sandbox.html#e2b)。
- 🔥 **[2026.10.09]** 支持 [System One 决策模型评测](https://evalscope.readthedocs.io/zh-cn/latest/user_guides/systemone.html)，新增 ANLI、BoolQ、BANKING77、ContractNLI 和 RewardBench v1。

[查看全部版本更新](https://github.com/modelscope/evalscope/releases)

<details><summary>更多历史更新</summary>

- 🔥 **[2026.08.24] v1.11.0** 引入可发布的评测版本标识，保障基准结果可复现；优化评测报告语义与不完整运行处理，并增强多模态媒体加载和任务配置校验。
- 🔥 **[2026.08.13]** 评测报告升级：统一指标语义，并改善 Agent Trace 步骤分组与工具调用/结果关联的可靠性。
- 🔥 **[2026.08.10]** 新增 **AutomationBench**、**JobBench**、**MiniWoB**、**OmniDocBench-v1.6**、**PerceptionBench**、**ScreenSpot-Pro**、**PLawBench**、**PMC-VQA**、**HiPhO**、**LogicVista** 和 **CC-OCR-V2** 基准。
- 🔥 **[2026.07.21]** 新增 **Claw-Eval**、**ResearchRubrics**、**Toolathlon**（Agent）、**TVBench**（视频）、**WideSearch**、**PerspectiveGap** 基准。
- 🔥 **[2026.07.03]** 新增 **CharXiv** & **BabyVision**（图表理解、视觉认知）及 **ERQA** & **WorldVQA**（实体识别 QA，支持 LLM judge + CoT）多模态基准。
- 🔥 **[2026.06.23]** Agent 与代码评测大幅扩展：新增 **BigCodeBench**、**SWE-bench Multilingual**、**BrowseComp**、**MCP-Atlas**、**GDPval** 基准；新增 **OpenCode** / **OpenHands** runner；适配器架构重构，引入 `AudioLanguageAdapter`、统一 `FunctionCallAdapter`、公开 `run_agent_loop` API。
- 🔥 **[2026.06.16]** 新增全参考**图像质量指标**（SSIM、PSNR 等）、长上下文基准（**LoCoMo QA**、**LongMemEval**）、**Caption** & **Maritime-OCR-Bench** 基准；Perf 模块支持统一 `--data-source` 参数及并行化请求生成。
- 🔥 **[2026.06.02]** **RAG 评测**模块重构：升级 MTEB 2.x 与 RAGAS 0.4.x，配置统一为 Pydantic 模型。参考[RAGEval 使用文档](https://evalscope.readthedocs.io/zh-cn/latest/user_guides/backend/rageval_backend/index.html)。
- 🔥 **[2026.05.27]** 新增 **Trie agentic 轨迹回放**压测：三个数据集插件（`trie_agentic_coding` / `trie_code_qa` / `trie_office_work`）可回放真实多轮 Agent 轨迹，支持逐轮 token 上限和工具调用延迟模拟；同时新增 `--duration` 墙钟时间预算（适用于所有压测模式）和 `Turn` 数据类。
- 🔥 **[2026.05.27]** 新增 **Vendor Verifier 基准**（`k2_verifier`、`kimi_verifier`、`minimax_verifier`），用于验证第三方 API 部署是否忠实复现官方模型行为，共享 `FunctionCallAdapter` 基类。
- 🔥 **[2026.05.26]** 新增 [GAIA](https://evalscope.readthedocs.io/zh-cn/latest/third_party/gaia.html) agent 基准（Docker sandbox 内多轮 ReAct + `bash`，复用官方规则评分器）和通用 [MCP 服务器](https://evalscope.readthedocs.io/zh-cn/latest/user_guides/agent/native.html#mcp)接入 —— 任何基于 `NativeAgentConfig` 的 benchmark 都可直接挂载 stdio / HTTP / SSE 的 MCP server（`fetch`、网页搜索、GitHub 等），无需 benchmark 端改动。
- 🔥 **[2026.05.22]** 新增 **外部 Agent Bridge** 模式：可直接评测 Anthropic [Claude Code](https://github.com/anthropics/claude-code)、OpenAI [Codex](https://github.com/openai/codex) 等成品 Agent CLI。Bridge 透明转发 CLI 的 LLM 请求（Anthropic Messages / OpenAI Chat / OpenAI Responses，含 SSE 流式响应）到评测模型，同时把完整交互轨迹录制为 `agent_trace`；通过 `@register_runner` 可接入任意第三方 CLI。详见[外部 Agent Bridge 指南](https://evalscope.readthedocs.io/zh-cn/latest/user_guides/agent/bridge.html)。
- 🔥 **[2026.05.19]** 新增对 [SWE-bench_Pro](https://evalscope.readthedocs.io/zh-cn/latest/third_party/swe_bench_pro.html) 与 [τ³-bench](https://evalscope.readthedocs.io/zh-cn/latest/third_party/tau3_bench.html) 的支持：SWE-bench_Pro 是 Scale AI 推出的更具挑战性的多语言、长周期软件工程基准，相比原始 SWE-bench 数据污染更少、覆盖语言更广，**推荐替代原始 SWE-bench 使用**，每个实例的 Docker 镜像直接从 DockerHub 拉取，无需本地构建；τ³-bench 是 tau-bench 系列的 v1.0.0 版本，在 τ²-bench 基础上新增 `banking_knowledge` 知识检索领域（RAG）、修复 75+ 项任务，并提供可插拔的检索流水线（BM25 / 稠密嵌入 / 重排序器 / 沙箱 shell）。

- 🔥 **[2026.05.15]** 新增 **Agent 评测模式**：所有基于 `DefaultDataAdapter` 的基准（GSM8K、AIME、IFEval 等）现在均可通过多轮 AgentLoop 驱动，支持可插拔策略（`function_calling` / `react` / `swe_bench_*`）、工具（`bash` / `python_exec` / `submit`）以及 `local` / `docker` 运行环境，每条样本的 `agent_trace` 会随评测结果落盘，并在仪表盘的预测视图中按步骤回放。详见[Agent 评测指南](https://evalscope.readthedocs.io/zh-cn/latest/user_guides/agent/native.html)。
- 🔥 **[2026.05.08]** 与 [LightSeek](https://lightseek.org/) 联合推出 [TokenSpeed](https://lightseek.org/blog/lightseek-tokenspeed.html)——面向 Agentic 工作负载的极速 LLM 推理引擎。EvalScope 提供 SWE-smith 压测流水线，基于真实 Coding Agent 轨迹衡量单 GPU 吞吐（TPM）与单用户延迟（TPS），作为 TokenSpeed 性能评测的官方基准工具。参考 [SWE-smith 使用指南](https://evalscope.readthedocs.io/zh-cn/latest/user_guides/stress_test/multi_turn.html#swe-smith) 快速上手。

- 🔥 **[2026.05.07]** 全新 Web 界面升级：使用 React + Vite 重构可视化平台，替换原有 Gradio 界面，提供更流畅的交互体验。
- 🔥 **[2026.04.23]** 支持在评测任务中记录性能（perf）指标，可在单次评测运行中同时追踪模型准确率与 TTFT、TPOT、吞吐量等推理效率指标。
- 🔥 **[2026.04.17]** 支持多轮对话性能压测，可对具备多轮上下文的对话模型服务进行负载测试，参考[使用文档](https://evalscope.readthedocs.io/zh-cn/latest/user_guides/stress_test/examples.html)。

- 🔥 **[2026.04.10]** 新增支持 [TIR-Bench](https://arxiv.org/abs/2511.01833)（Thinking-with-Images Reasoning Benchmark），一个面向视觉语言模型的多模态推理基准。
- 🔥 **[2026.03.24]** 支持 Agent Skill，任何支持 Skill/Tool 调用的 Agent 模型均可通过自然语言直接驱动 EvalScope 完成模型评测、性能压测和结果可视化。
- 🔥 **[2026.03.09]** 支持评测进度追踪和自动生成HTML格式可视化报告。
- 🔥 **[2026.03.02]** 支持Anthropic Claude API评测，通过`--eval-type anthropic_api`指定使用Anthropic API服务进行评测。
- 🔥 **[2026.02.03]** 全面更新数据集说明文档，添加数据信息统计、数据样例、使用方法等部分，参考[支持的数据集](https://evalscope.readthedocs.io/zh-cn/latest/get_started/supported_dataset/llm.html)
- 🔥 **[2026.01.13]** 支持Embedding和Rerank模型服务压测，参考[使用文档](https://evalscope.readthedocs.io/zh-cn/latest/user_guides/stress_test/examples.html#embedding)
- 🔥 **[2025.12.26]** 支持Terminal-Bench-2.0，用于评估 AI Agent在 89 个真实世界的多步骤终端任务上的表现，参考[使用文档](https://evalscope.readthedocs.io/zh-cn/latest/third_party/terminal_bench.html)
- 🔥 **[2025.12.18]** 支持SLA自动调优模型API服务，自动测试模型服务在特定时延、TTFT、吞吐量下的最高并发，参考[使用文档](https://evalscope.readthedocs.io/zh-cn/latest/user_guides/stress_test/sla_auto_tune.html)
- 🔥 **[2025.12.16]** 支持Fleurs、LibriSpeech等音频评测基准；支持MultiplE、MBPP等多语言代码评测基准。
- 🔥 **[2025.12.02]** 支持自定义多模态VQA评测，参考[使用文档](https://evalscope.readthedocs.io/zh-cn/latest/advanced_guides/custom_dataset/vlm.html) ；支持模型服务压测在 ClearML 上可视化，参考[使用文档](https://evalscope.readthedocs.io/zh-cn/latest/user_guides/stress_test/examples.html#clearml)。
- 🔥 **[2025.11.26]** 新增支持 OpenAI-MRCR、GSM8K-V、MGSM、MicroVQA、IFBench、SciCode 评测基准。
- 🔥 **[2025.11.18]** 支持自定义 Function-Call（工具调用）数据集，来测试模型能否适时并正确调用工具，参考[使用文档](https://evalscope.readthedocs.io/zh-cn/latest/advanced_guides/custom_dataset/llm.html#fc)
- 🔥 **[2025.11.14]** 新增支持SWE-bench_Verified, SWE-bench_Lite, SWE-bench_Verified_mini 代码评测基准，参考[使用文档](https://evalscope.readthedocs.io/zh-cn/latest/third_party/swe_bench.html)。
- 🔥 **[2025.11.12]** 新增`pass@k`、`vote@k`、`pass^k`等指标聚合方法；新增支持A_OKVQA, CMMU, ScienceQ, V*Bench等多模态评测基准。
- 🔥 **[2025.11.07]** 新增支持τ²-bench，是 τ-bench 的扩展与增强版本，包含一系列代码修复，并新增了电信（telecom）领域的故障排查场景，参考[使用文档](https://evalscope.readthedocs.io/zh-cn/latest/third_party/tau2_bench.html)。
- 🔥 **[2025.10.30]** 新增支持BFCL-v4，支持agent的网络搜索和长期记忆能力的评测，参考[使用文档](https://evalscope.readthedocs.io/zh-cn/latest/third_party/bfcl_v4.html)。
- 🔥 **[2025.10.27]** 新增支持LogiQA, HaluEval, MathQA, MRI-QA, PIQA, QASC, CommonsenseQA等评测基准。感谢 @[penguinwang96825](https://github.com/penguinwang96825) 提供代码实现。
- 🔥 **[2025.10.26]** 新增支持Conll-2003, CrossNER, Copious, GeniaNER, HarveyNER, MIT-Movie-Trivia, MIT-Restaurant, OntoNotes5, WNUT2017 等命名实体识别评测基准。感谢 @[penguinwang96825](https://github.com/penguinwang96825) 提供代码实现。
- 🔥 **[2025.10.21]** 优化代码评测中的沙箱环境使用，支持在本地和远程两种模式下运行，具体参考[使用文档](https://evalscope.readthedocs.io/zh-cn/latest/user_guides/sandbox.html)。
- 🔥 **[2025.10.20]** 新增支持PolyMath, SimpleVQA, MathVerse, MathVision, AA-LCR 等评测基准；优化evalscope perf表现，对齐vLLM Bench，具体参考[使用文档](https://evalscope.readthedocs.io/zh-cn/latest/user_guides/stress_test/vs_vllm_bench.html)。
- 🔥 **[2025.10.14]** 新增支持OCRBench, OCRBench-v2, DocVQA, InfoVQA, ChartQA, BLINK 等图文多模态评测基准。
- 🔥 **[2025.09.22]** 代码评测基准(HumanEval, LiveCodeBench)支持在沙箱环境中运行，要使用该功能需先安装[ms-enclave](https://github.com/modelscope/ms-enclave)。
- 🔥 **[2025.09.19]** 新增支持RealWorldQA、AI2D、MMStar、MMBench、OmniBench等图文多模态评测基准，和Multi-IF、HealthBench、AMC等纯文本评测基准。
- 🔥 **[2025.09.05]** 支持视觉-语言多模态大模型的评测任务，例如：MathVista、MMMU，更多支持数据集请[参考](https://evalscope.readthedocs.io/zh-cn/latest/get_started/supported_dataset/vlm.html)。
- 🔥 **[2025.09.04]** 支持图像编辑任务评测，支持[GEdit-Bench](https://modelscope.cn/datasets/stepfun-ai/GEdit-Bench) 评测基准，使用方法[参考](https://evalscope.readthedocs.io/zh-cn/latest/user_guides/aigc/image_edit.html)。
- 🔥 **[2025.08.22]** 框架重构，不兼容的变更详见 [v1.0.0 发布说明](https://github.com/modelscope/evalscope/releases/tag/v1.0.0)。
- 🔥 **[2025.07.18]** 模型压测支持随机生成图文数据，用于多模态模型压测，使用方法[参考](https://evalscope.readthedocs.io/zh-cn/latest/user_guides/stress_test/examples.html#id4)。
- 🔥 **[2025.07.16]** 支持[τ-bench](https://github.com/sierra-research/tau-bench)，用于评估 AI Agent在动态用户和工具交互的实际环境中的性能和可靠性，使用方法[参考](https://evalscope.readthedocs.io/zh-cn/latest/third_party/tau_bench.html)。
- 🔥 **[2025.07.14]** 支持"人类最后的考试"([Humanity's-Last-Exam](https://modelscope.cn/datasets/cais/hle))，这一高难度评测基准，使用方法[参考](https://evalscope.readthedocs.io/zh-cn/latest/benchmarks/hle.html)。
- 🔥 **[2025.07.03]** 重构了竞技场模式，支持自定义模型对战，输出模型排行榜，以及对战结果可视化，使用[参考](https://evalscope.readthedocs.io/zh-cn/latest/user_guides/arena.html)。
- 🔥 **[2025.06.28]** 优化自定义数据集评测，支持无参考答案评测；优化LLM裁判使用，预置"无参考答案直接打分" 和 "判断答案是否与参考答案一致"两种模式，使用[参考](https://evalscope.readthedocs.io/zh-cn/latest/advanced_guides/custom_dataset/llm.html#qa)
- 🔥 **[2025.06.19]** 新增支持[BFCL-v3](https://modelscope.cn/datasets/AI-ModelScope/bfcl_v3)评测基准，用于评测模型在多种场景下的函数调用能力，使用[参考](https://evalscope.readthedocs.io/zh-cn/latest/third_party/bfcl_v3.html)。
- 🔥 **[2025.06.02]** 新增支持大海捞针测试（Needle-in-a-Haystack），指定`needle_haystack`即可进行测试，并在`outputs/reports`文件夹下生成对应的heatmap，直观展现模型性能，使用[参考](https://evalscope.readthedocs.io/zh-cn/latest/third_party/needle_haystack.html)。
- 🔥 **[2025.05.29]** 新增支持[DocMath](https://modelscope.cn/datasets/yale-nlp/DocMath-Eval/summary)和[FRAMES](https://modelscope.cn/datasets/iic/frames/summary)两个长文档评测基准，使用注意事项请查看[文档](https://evalscope.readthedocs.io/zh-cn/latest/get_started/supported_dataset/index.html)
- 🔥 **[2025.05.16]** 模型服务性能压测支持设置多种并发，并输出性能压测报告，[参考示例](https://evalscope.readthedocs.io/zh-cn/latest/user_guides/stress_test/quick_start.html#id3)。
- 🔥 **[2025.05.13]** 新增支持[ToolBench-Static](https://modelscope.cn/datasets/AI-ModelScope/ToolBench-Static)数据集，评测模型的工具调用能力，参考[使用文档](https://evalscope.readthedocs.io/zh-cn/latest/third_party/toolbench.html)；支持[DROP](https://modelscope.cn/datasets/AI-ModelScope/DROP/dataPeview)和[Winogrande](https://modelscope.cn/datasets/AI-ModelScope/winogrande_val)评测基准，评测模型的推理能力。
- 🔥 **[2025.04.29]** 新增Qwen3评测最佳实践，[欢迎阅读📖](https://evalscope.readthedocs.io/zh-cn/latest/best_practice/qwen3.html)
- 🔥 **[2025.04.27]** 支持文生图评测：支持MPS、HPSv2.1Score等8个指标，支持EvalMuse、GenAI-Bench等评测基准，参考[使用文档](https://evalscope.readthedocs.io/zh-cn/latest/user_guides/aigc/t2i.html)
- 🔥 **[2025.04.10]** 模型服务压测工具支持`/v1/completions`端点（也是vLLM基准测试的默认端点）
- 🔥 **[2025.04.08]** 支持OpenAI API兼容的Embedding模型服务评测，查看[使用文档](https://evalscope.readthedocs.io/zh-cn/latest/user_guides/backend/rageval_backend/mteb.html#api-dashscope-openai)
- 🔥 **[2025.03.27]** 新增支持[AlpacaEval](https://www.modelscope.cn/datasets/AI-ModelScope/alpaca_eval/dataPeview)和[ArenaHard](https://modelscope.cn/datasets/AI-ModelScope/arena-hard-auto-v0.1/summary)评测基准，使用注意事项请查看[文档](https://evalscope.readthedocs.io/zh-cn/latest/get_started/supported_dataset/index.html)
- 🔥 **[2025.03.20]** 模型推理服务压测支持random生成指定范围长度的prompt，参考[使用指南](https://evalscope.readthedocs.io/zh-cn/latest/user_guides/stress_test/examples.html#id4)
- 🔥 **[2025.03.13]** 新增支持[LiveCodeBench](https://www.modelscope.cn/datasets/evalscope/livecodebench_code_generation_lite_parquet/summary)代码评测基准，指定`live_code_bench`即可使用；支持QwQ-32B 在LiveCodeBench上评测，参考[最佳实践](https://evalscope.readthedocs.io/zh-cn/latest/best_practice/eval_qwq.html)。
- 🔥 **[2025.03.11]** 新增支持[SimpleQA](https://modelscope.cn/datasets/AI-ModelScope/SimpleQA/summary)和[Chinese SimpleQA](https://modelscope.cn/datasets/AI-ModelScope/Chinese-SimpleQA/summary)评测基准，用与评测模型的事实正确性，指定`simple_qa`和`chinese_simpleqa`使用。同时支持指定裁判模型，参考[相关参数说明](https://evalscope.readthedocs.io/zh-cn/latest/get_started/parameters.html)。
- 🔥 **[2025.03.07]** 新增QwQ-32B模型评测最佳实践，评测了模型的推理能力以及推理效率，参考[📖QwQ-32B模型评测最佳实践](https://evalscope.readthedocs.io/zh-cn/latest/best_practice/eval_qwq.html)。
- 🔥 **[2025.03.04]** 新增支持[SuperGPQA](https://modelscope.cn/datasets/m-a-p/SuperGPQA/summary)数据集，其覆盖 13 个门类、72 个一级学科和 285 个二级学科，共 26,529 个问题，指定`super_gpqa`即可使用。
- 🔥 **[2025.03.03]** 新增支持评测模型的智商和情商，参考[📖智商和情商评测最佳实践](https://evalscope.readthedocs.io/zh-cn/latest/best_practice/iquiz.html)，来测测你家的AI有多聪明？
- 🔥 **[2025.02.27]** 新增支持评测推理模型的思考效率，参考[📖思考效率评测最佳实践](https://evalscope.readthedocs.io/zh-cn/latest/best_practice/think_eval.html)，该实现参考了[Overthinking](https://doi.org/10.48550/arXiv.2412.21187) 和 [Underthinking](https://doi.org/10.48550/arXiv.2501.18585)两篇工作。
- 🔥 **[2025.02.25]** 新增支持[MuSR](https://modelscope.cn/datasets/AI-ModelScope/MuSR)和[ProcessBench](https://www.modelscope.cn/datasets/Qwen/ProcessBench/summary)两个模型推理相关评测基准，datasets分别指定`musr`和`process_bench`即可使用。
- 🔥 **[2025.02.18]** 支持AIME25数据集，包含15道题目（Grok3 在该数据集上得分为93分）
- 🔥 **[2025.02.13]** 支持DeepSeek蒸馏模型评测，包括AIME24, MATH-500, GPQA-Diamond数据集，参考[最佳实践](https://evalscope.readthedocs.io/zh-cn/latest/best_practice/deepseek_r1_distill.html)；支持指定`eval_batch_size`参数，加速模型评测
- 🔥 **[2025.01.20]** 支持可视化评测结果，包括单模型评测结果和多模型评测结果对比，参考[📖可视化评测结果](https://evalscope.readthedocs.io/zh-cn/latest/get_started/visualization.html)
- 🔥 **[2025.01.07]** Native backend: 支持模型API评测，参考[📖模型API评测指南](https://evalscope.readthedocs.io/zh-cn/latest/get_started/basic_usage.html#api)；新增支持`ifeval`评测基准。
- 🔥🔥 **[2024.12.31]** 支持基准评测添加，参考[📖基准评测添加指南](https://evalscope.readthedocs.io/zh-cn/latest/advanced_guides/add_benchmark.html)
- 🔥 **[2024.12.13]** 模型评测优化，不再需要传递`--template-type`参数；支持`evalscope eval --args`启动评测。
- 🔥 **[2024.11.26]** 模型推理压测工具重构完成：支持本地启动推理服务、支持Speed Benchmark。
- 🔥 **[2024.10.31]** 多模态RAG评测最佳实践发布。
- 🔥 **[2024.10.23]** 支持多模态RAG评测。
- 🔥 **[2024.10.8]** 支持RAG评测。
- 🔥 **[2024.09.18]** 文档添加博客模块。
- 🔥 **[2024.09.12]** 支持 LongWriter 评测。
- 🔥 **[2024.08.30]** 支持自定义数据集评测。
- 🔥 **[2024.08.20]** 更新了官方文档。
- 🔥 **[2024.08.09]** 简化安装方式，优化多模态模型评测体验。
- 🔥 **[2024.07.31]** 重要修改：`llmuses`包名修改为`evalscope`，请同步修改您的代码。
- 🔥 **[2024.07.26]** 支持**VLMEvalKit**作为第三方评测框架。
- 🔥 **[2024.06.29]** 支持**OpenCompass**作为第三方评测框架。
- 🔥 **[2024.06.13]** EvalScope与SWIFT微调框架集成；接入Agent评测集ToolBench。

</details>

## 🚀 快速开始

### 安装

使用 Python 3.11 或更高版本。

```bash
pip install evalscope
```

如需从源码安装或添加可选依赖，请参阅[安装指南](https://evalscope.readthedocs.io/zh-cn/latest/get_started/installation.html)。

以下三种方式任选一种。示例同时评测 GSM8K 和 ARC，首次运行会下载数据集。

### 方式 1. 评测在线模型 API

已有兼容 OpenAI 的模型服务时，无需本地 GPU。以 DashScope 为例，先将密钥保存到环境变量 `DASHSCOPE_API_KEY`。使用其他服务时，替换模型名、API 基础地址和密钥。调用付费服务会产生费用。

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

### 方式 2. 评测本地模型

先安装适合本机的 PyTorch 和 Accelerate。首次运行会从 ModelScope 下载模型权重，也可以将 `--model` 换成本地模型目录。

```bash
evalscope eval \
  --model Qwen/Qwen2.5-0.5B-Instruct \
  --datasets gsm8k arc \
  --limit 5
```

### 方式 3. 使用 Python

在方式 1 中设置好三个环境变量后，可以直接在 Python 中提交相同的评测任务。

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

也可以使用[字典、YAML 或 JSON 配置](https://evalscope.readthedocs.io/zh-cn/latest/get_started/basic_usage.html)。

### 输出结果

`--limit 5` 表示每个子集最多取 5 题。GSM8K 有一个子集，ARC 有两个，因此共评测 15 题。下表是按方式 2 在本地运行一次的结果，仅用于说明报告的读法。

| Model | Dataset | Metric | Subset | Num | Correct | Score |
| --- | --- | --- | --- | ---: | ---: | ---: |
| Qwen2.5-0.5B-Instruct | ARC | Accuracy ↑ | ARC-Easy | 5 | 3 | 60% |
| Qwen2.5-0.5B-Instruct | ARC | Accuracy ↑ | ARC-Challenge | 5 | 3 | 60% |
| Qwen2.5-0.5B-Instruct | ARC | Accuracy ↑ | OVERALL | 10 | 6 | 60% |
| Qwen2.5-0.5B-Instruct | GSM8K | Accuracy ↑ | main | 5 | 2 | 40% |

ARC 的 `OVERALL` 汇总两个子集，10 题中答对了 6 题。去掉 `--limit 5` 可评测完整测试集。

结果保存在 `outputs/<时间戳>/`。打开 `reports/report.html` 查看汇总，在 `predictions/` 和 `reviews/` 中查看原始回答和评分记录。要在网页中对比多次运行，请在包含 `outputs` 的目录执行以下命令。

```bash
pip install 'evalscope[service]'
evalscope service --host 127.0.0.1 --outputs outputs
```

打开终端打印的地址，默认为 [http://127.0.0.1:9000/dashboard](http://127.0.0.1:9000/dashboard)。

## 📈 进阶用法

### 自定义评测参数

下面的命令在 GSM8K 上不提供示范答案，也不使用随机采样，每次回答最多生成 512 个 token。

```bash
evalscope eval \
  --model Qwen/Qwen2.5-0.5B-Instruct \
  --datasets gsm8k \
  --dataset-args '{"gsm8k": {"few_shot_num": 0}}' \
  --generation-config '{"do_sample": false, "max_tokens": 512}' \
  --limit 5
```

用 `--model-args` 调整模型加载方式，`--generation-config` 控制生成参数，`--dataset-args` 为每个数据集单独配置评测条件。详见[全部参数](https://evalscope.readthedocs.io/zh-cn/latest/get_started/parameters.html)。

### ⚔️ 竞技场模式 (Arena)

在同一批问题上收集各模型的回答，再让裁判模型逐题比较候选模型和基线模型，得到胜率和 Elo 排名。详见[竞技场使用指南](https://evalscope.readthedocs.io/zh-cn/latest/user_guides/arena.html)。

```text
# 胜率示例
Model           WinRate (%)  CI (%)
------------  -------------  ---------------
qwen2.5-72b            69.3  (-13.3 / +12.2)
qwen2.5-7b             50    (+0.0 / +0.0)
qwen2.5-0.5b            4.7  (-2.5 / +4.4)
```

### 🖊️ 自定义数据集评测

从一份包含问题和参考答案的 JSONL 文件开始，选择与任务匹配的数据格式。除问答和选择题外，还支持多模态、Embedding、CLIP 和已录制的 Agent 轨迹。查看[数据格式与示例](https://evalscope.readthedocs.io/zh-cn/latest/advanced_guides/custom_dataset/index.html)。

### 更多用法

- [裁判模型（LLM-as-a-Judge）](https://evalscope.readthedocs.io/zh-cn/latest/get_started/parameters.html#judge)　配置裁判模型和评分规则，评估开放式回答。
- [Agent 评测](https://evalscope.readthedocs.io/zh-cn/latest/user_guides/agent/index.html)　配置工具、MCP 服务和执行环境，回放多轮任务。
- [评测诊断](https://evalscope.readthedocs.io/zh-cn/latest/user_guides/diagnosis.html)　从已有报告定位失败样本，检查回答、评分和工具调用。
- [混合评测集](https://evalscope.readthedocs.io/zh-cn/latest/advanced_guides/collection/index.html)　从多个数据集按权重抽样，计算综合得分。
- [续跑与重新评分](https://evalscope.readthedocs.io/zh-cn/latest/get_started/basic_usage.html)　用 `--use-cache` 继续中断的评测。加上 `--rerun-review` 可用已保存的回答重新评分。
- [System One](https://evalscope.readthedocs.io/zh-cn/latest/user_guides/systemone.html)　评测决策模型，查看选项概率和置信度。

## ⚡ 推理性能评测工具

使用 `evalscope perf` 测试模型服务在不同并发下的响应速度和吞吐量。下面的命令沿用快速开始中方式 1 的环境变量。压测的 `--url` 需要完整接口地址，因此要在 API 基础地址后加上 `/chat/completions`。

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

第一轮以并发 1 发送 10 个请求，第二轮以并发 4 发送 20 个请求。默认情况下，每轮开始前还会发送一次连通性检查请求。正式请求使用同一条提示词，适合检查服务和熟悉报告。使用付费 API 时请留意调用费用。

先检查请求成功率，再比较首个 token 的等待时间（TTFT）、后续每个 token 的平均生成时间（TPOT）、相邻输出间隔（ITL）和吞吐量。每次运行的结果目录中包含 `performance_summary.txt` 和 `perf_report.html`。

要估算实际业务负载下的性能，可以[调整输入输出长度、回放请求](https://evalscope.readthedocs.io/zh-cn/latest/user_guides/stress_test/examples.html)，或[模拟多轮对话](https://evalscope.readthedocs.io/zh-cn/latest/user_guides/stress_test/multi_turn.html)。如果已有延迟和成功率目标，可以用 [SLA 自动调优](https://evalscope.readthedocs.io/zh-cn/latest/user_guides/stress_test/sla_auto_tune.html)搜索符合要求的最大并发数。

下图用模拟数据展示三个模型的吞吐量。在这个例子中，并发数从 8 增至 16，每秒完成的请求数几乎没有增加。查看[性能测试教程](https://evalscope.readthedocs.io/zh-cn/latest/user_guides/stress_test/quick_start.html)了解如何设置多档并发。

<p align="center">
    <a href="https://sail-moe.oss-cn-hangzhou.aliyuncs.com/yunlin/images/evalscope/doc/1_51/throughput.webp"><img src="https://sail-moe.oss-cn-hangzhou.aliyuncs.com/yunlin/images/evalscope/doc/1_51/throughput.webp" alt="不同并发下的请求吞吐量和 Token 吞吐量" width="100%"></a>
</p>

## 🧪 其他评测后端
EvalScope 默认使用 Native 后端。若已有其他框架的评测配置，可选择对应的后端。

- **OpenCompass**: 专注于纯文本评测。 [📖 使用指南](https://evalscope.readthedocs.io/zh-cn/latest/user_guides/backend/opencompass_backend.html)
- **VLMEvalKit**: 专注于多模态评测。 [📖 使用指南](https://evalscope.readthedocs.io/zh-cn/latest/user_guides/backend/vlmevalkit_backend.html)
- **RAGEval**: 专注于 RAG 评测，支持 Embedding 和 Reranker 模型。 [📖 使用指南](https://evalscope.readthedocs.io/zh-cn/latest/user_guides/backend/rageval_backend/index.html)
- [第三方评测工具](https://evalscope.readthedocs.io/zh-cn/latest/third_party/index.html)，包括 [ToolBench](https://evalscope.readthedocs.io/zh-cn/latest/third_party/toolbench.html) 等。

<details><summary>🏛️ 整体架构</summary>

<p align="center">
    <a href="https://sail-moe.oss-cn-hangzhou.aliyuncs.com/yunlin/images/evalscope/doc/1_51/architecture-zh.webp"><img src="https://sail-moe.oss-cn-hangzhou.aliyuncs.com/yunlin/images/evalscope/doc/1_51/architecture-zh.webp" width="100%" alt="模型评测、Agent 评测和压测的输入、运行过程与结果"></a>
</p>

1.  **输入层**
    - **模型来源**: API模型（OpenAI API）、本地模型（ModelScope）
    - **数据集**: 标准评测基准（MMLU/GSM8k等）、自定义数据（MCQ/QA）

2.  **核心功能**
    - **多后端评估**: 原生后端、OpenCompass、MTEB、VLMEvalKit、RAGAS
    - **性能监控**: 支持多种模型服务 API 和数据格式，追踪 TTFT/TPOT 等指标
    - **工具扩展**: 集成 Tool-Bench, Needle-in-a-Haystack 等

3.  **输出层**
    - **结构化报告**: 支持 JSON, Table, Logs
    - **可视化平台**: 支持 Web Dashboard, Wandb, SwanLab

</details>


## ❤️ 社区与支持

欢迎加入我们的社区，与其他开发者交流并获取帮助。

[Discord Group](https://discord.gg/xc66bMxc4h)              |  微信群 | 钉钉群
:-------------------------:|:-------------------------:|:-------------------------:
<img src="docs/asset/discord_qr.png" width="160" height="160">  |  <img src="https://raw.githubusercontent.com/modelscope/ms-swift/main/asset/wechat.png" width="160" height="160"> | <img src="docs/asset/dingding.png" width="160" height="160">

## 👷‍♂️ 贡献

欢迎提交问题和改进建议。参与开发请阅读[贡献指南](CONTRIBUTING.md)。如需添加新的评测基准，请参考[基准接入教程](https://evalscope.readthedocs.io/zh-cn/latest/advanced_guides/add_benchmark.html)。

感谢所有为 EvalScope 做出贡献的开发者！

<a href="https://github.com/modelscope/evalscope/graphs/contributors" target="_blank">
  <table>
    <tr>
      <th colspan="2">
        <br><img src="https://contrib.rocks/image?repo=modelscope/evalscope"><br><br>
      </th>
    </tr>
  </table>
</a>

## 📚 引用

如果您在研究中使用了 EvalScope，请引用我们的工作：
```bibtex
@misc{evalscope_2024,
    title={{EvalScope}: Evaluation Framework for Large Models},
    author={ModelScope Team},
    year={2024},
    url={https://github.com/modelscope/evalscope}
}
```
