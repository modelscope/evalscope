# 简介

[EvalScope](https://github.com/modelscope/evalscope) 是魔搭社区的模型评测框架。你可以用相同的题目比较不同模型的表现，查看单题回答和判分依据，也可以测量推理服务在不同并发下的响应速度。

如果已有兼容 OpenAI 的模型服务或想在本地加载模型，可以按[快速上手](basic_usage.md)评测 5 道数学题，检查模型能否正常回答、结果能否正确保存。

## 整体架构

![模型评测、Agent 评测和压测的输入、运行过程与结果](https://sail-moe.oss-cn-hangzhou.aliyuncs.com/yunlin/images/evalscope/doc/1_51/architecture-zh.webp)

1. **选择模型和数据**。连接模型 API 或加载本地权重，选择[内置数据集](supported_dataset/index.md)或[准备自己的样本](../advanced_guides/custom_dataset/index.md)。
2. **运行评测**。能力评测按任务规则或裁判模型给回答打分。[性能压测](../user_guides/stress_test/index.md)则统计请求成功率、首个 token 的等待时间（TTFT）、首个 token 之后平均每个输出 token 的生成时间（TPOT）和吞吐量。
3. **查看结果**。在终端看汇总，也可以[打开仪表盘](visualization.md#安装与启动)查看单题、比较模型或分析压测结果。

## 框架特点

- **大语言模型**。用 GSM8K 测数学解题能力，用 MMLU、CMMLU 或 C-Eval 测多学科知识。要比较开放式回答，可以用[竞技场](../user_guides/arena.md)让裁判模型比较候选模型和基线模型的回答。
- **多模态模型**。从[多模态数据集](supported_dataset/vlm.md)中选择图文、视频或音频任务，例如用 OCRBench 测文字识别能力。
- **检索与图文匹配**。用 [RAGEval](../user_guides/backend/rageval_backend/index.md) 评测 Embedding、Reranker 和 CLIP 模型。
- **图像生成与编辑**。用 [AIGC 评测](../user_guides/aigc/index.md)检查生成的图像是否符合文字描述，或编辑后的图片是否满足修改要求。
- **已有评测和训练流程**。可以使用 [OpenCompass 或 VLMEvalKit 等后端](../user_guides/backend/index.md)，也可以在 [ms-swift](https://github.com/modelscope/ms-swift) 中[发起评测](../best_practice/swift_integration.md)。
