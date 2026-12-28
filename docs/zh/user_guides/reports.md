# 查看评测报告

[启动 WebUI](../get_started/visualization.md#安装与启动) 后，打开**评估**。想知道换了模型后哪些题答得更好，可以直接[对比两次评测](compare.md)。

## 评测报告列表

在**评估**页按模型或数据集筛选报告，也可以按模型分组。点击一行查看详情，勾选一份打开 HTML 报告，勾选多份对比得分。比较前请确认样本范围和评分方法一致。

![勾选同一轮的三份报告，点击右下角的对比按钮](https://sail-moe.oss-cn-hangzhou.aliyuncs.com/yunlin/images/evalscope/doc/webui/20261221-b9926e99/reports-zh.webp)

## 评测结果

打开报告，在左侧选择数据集，即可查看总分和各子集的得分。报告还会显示运行时记录的首个 Token 延迟（TTFT）、平均延迟和 Token 用量。

![model-C 在 MMLU 的八个子集上的得分，以及本次运行的耗时与用量](https://sail-moe.oss-cn-hangzhou.aliyuncs.com/yunlin/images/evalscope/doc/webui/20261221-b9926e99/results-zh.webp)

## 结果诊断

在**结果诊断**中点击一个问题，查看相关样本和工具调用。基础分析直接使用已有结果。选择模型分析前，请检查发送内容和调用上限，详见[评测诊断](diagnosis.md)。

## 样本详情

选择子集，逐题查看问题、回答、参考答案和评分。点击图片可放大。[Agent 轨迹](agent/index.md#trace-可视化)中还可以查看工具参数和返回值。

## 数据集导航

在评测结果、结果诊断和样本详情之间切换时，当前数据集保持不变。
