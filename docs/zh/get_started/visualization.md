# 可视化

WebUI 可以直接读取[已有的评测和压测结果](#安装与启动)。要发起新任务，见[在 WebUI 中创建任务](../user_guides/web_tasks.md)。

(webui-quickstart)=
## 快速体验

仓库自带两份 IFEval 报告。用它们比较两个模型的回答，无需 API Key。已有源码时，跳过 `git clone` 和 `cd`，在仓库根目录运行命令。

```bash
pip install -U 'evalscope[service]'
git clone --depth 1 https://github.com/modelscope/evalscope.git
cd evalscope
evalscope service --host 127.0.0.1 --outputs examples/viz
```

1. 打开终端打印的网址。在**评估**中勾选 `qwen-plus` 和 `qwen3-max`，点击**对比**。
2. 在**分数对比**中选择**相对基准**，将 `qwen-plus` 设为基准。两份报告的 IFEval 得分分别为 90% 和 80%。
3. 点击 IFEval 的分差 **-10 pp**。页面会打开**回答对比**，直接显示**新增答错**的题目。旧版可在**预测对比**中选择 IFEval 的 `default` 子集，将阈值设为 0.99，分别为 `qwen-plus` 选**高于**、`qwen3-max` 选**低于**。

10 道题里，两个模型只有第 8 题的评分不同。题目要求整封信都用小写。`qwen3-max` 在署名 `[Your Name]` 中用了两个大写字母，得分为 0。`qwen-plus` 得了满分。

也可以[用命令行对比这两份报告](../user_guides/compare.md#用命令行和-python-对比)，直接列出由对变错的题。

如果列表为空，请确认当前目录下有 `examples/viz/qwen-plus/reports`。下文截图来自其他任务。

## 安装与启动

### 1. 安装依赖

发布包已包含前端。如果上面已经安装过，可以跳过这一步。使用主分支源码时，请按[安装指南](installation.md)构建前端。

```bash
pip install -U 'evalscope[service]'
```

### 2. 启动服务

已有报告时，在 `outputs` 的上级目录运行以下命令。首次启动还没有报告时，省略 `--outputs outputs`。

```bash
evalscope service --host 127.0.0.1 --outputs outputs
```

打开终端打印的网址，默认为 `http://127.0.0.1:9000/dashboard`。

- **切换目录**　在**看板**或**评估**页输入多次运行的上级目录（默认 `./outputs`），点击**扫描**。选择单次运行的 `reports` 目录会漏掉其他报告。
- **更换端口**　如果 9000 已被占用，加上 `--port 9001`。
- **远程访问**　填写服务端可读的路径。省略 `--host` 时服务会监听所有网络接口（`0.0.0.0`），请限制访问范围。

### 3. 界面设置

右上角可切换语言和主题。遇到 404 或找不到报告时，见[常见问题](faq.md)。

## 功能介绍

### 评测报告列表

在**评估**中选择一份报告，[查看得分、用量和样本详情](../user_guides/reports.md)。

(webui-comparison)=
### 多模型对比

<span id="得分对比"></span><span id="模型管理"></span>

勾选多份报告，点击**对比**。[查看哪些题进步或退步](../user_guides/compare.md)，也可以按业务占比重新计算通过率。

(webui-predictions)=
<span id="预测对比"></span>

#### 回答对比

要并排查看两到三个模型的回答，见[按分数筛选回答](../user_guides/compare.md#按分数筛选)。

### 单模型评测详情

<span id="评测结果"></span><span id="结果诊断"></span><span id="样本详情"></span><span id="数据集导航"></span>

在报告的**结果诊断**中[排查失败样本](../user_guides/diagnosis.md)。

[Agent 轨迹](../user_guides/agent/index.md#trace-可视化)将工具参数和返回放在同一张卡片中。轨迹较长时，可以从左侧目录跳到指定步骤。直连记录取决于 CLI 输出，Bridge 还可以显示转发的模型请求。要[导入轨迹或单独评分](../advanced_guides/custom_dataset/recorded_agent.md)，请回到评测报告列表。

(webui-dashboard)=
### 仪表盘

在**看板 → 评测**中搜索模型或基准，展开一行查看历史得分。勾选两次运行，点击底部的**对比**，即可逐题查看回答的变化。

![展开 model-A 的 ARC 历史记录，查看 18 次得分和最近一次的变化](https://sail-moe.oss-cn-hangzhou.aliyuncs.com/yunlin/images/evalscope/doc/webui/20261221-b9926e99/dashboard-zh.webp)

切换页签或搜索会保留选择，重新扫描或更换目录会清空选择。

### 评测基准浏览

在**基准测试 → 浏览目录**中按任务类型、标签或名称筛选。点击卡片查看任务说明、样本量和指标。选好基准后可以[估算费用](../user_guides/web_tasks.md#估算评测费用)。

(webui-performance)=
### 压测结果对比

在**性能**中勾选多条记录，点击**对比**。比较不同并发下的吞吐量时，保持输入长度、输出上限、流式设置和负载方式一致，同时查看成功率和延迟。

![三个服务在 12 档并发下的延迟、首个 Token 延迟、TPOT、吞吐量和成功率](https://sail-moe.oss-cn-hangzhou.aliyuncs.com/yunlin/images/evalscope/doc/webui/20261221-b9926e99/perf-zh.webp)

单次运行的延迟百分位和每条请求的结束原因见[运行明细](../user_guides/stress_test/quick_start.md#web-dashboard)。

### 在线评测与压测

在**任务**中选择**模型评估**或**性能测试**。模型连接、取样和执行环境的设置见[在 WebUI 中创建任务](../user_guides/web_tasks.md)。
