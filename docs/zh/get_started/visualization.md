# 可视化

用 EvalScope 网页查看评测报告、对比两个模型在同一道题上的回答，或查看服务压测结果。已有评测结果时，直接指定输出目录即可。尚未运行评测，可以用下方的[示例报告](#快速体验)。

## 安装与启动

### 1. 安装依赖

安装可视化所需的依赖库：

```bash
pip install 'evalscope[service]' -U
```

```{note}
可视化功能需要 `evalscope>=0.10.0` 生成的评测报告。若版本过低，请先升级并重新运行评测。
```

### 2. 启动服务

在包含 `outputs` 的目录下执行以下命令。如果要使用示例报告，请直接跳到[快速体验](#快速体验)，只需启动一次服务。

```bash
evalscope service --host 127.0.0.1
```

服务启动后，在浏览器中打开打印的 Dashboard URL（默认为 `http://127.0.0.1:9000`）即可访问。

支持的命令行参数如下：

- `--host`：服务器监听地址，默认为 `0.0.0.0`。
- `--port`：服务器端口，默认为 `9000`。
- `--outputs`：指定评测报告所在的根目录，默认为 `./outputs`。
- `--debug`：启用调试模式。

### 3. 界面设置

Web 界面顶部导航栏右侧提供以下快捷操作：

- **语言切换**：点击语言按钮可在中文和 English 之间切换界面语言。
- **主题切换**：点击日/月图标可在浅色模式和深色模式之间切换。

## 快速体验

安装上面的依赖后，在空目录中运行以下命令。如果已经下载源码，在仓库根目录只运行最后一行。

```bash
git clone https://github.com/modelscope/evalscope
cd evalscope
evalscope service --host 127.0.0.1 --outputs examples/viz
```

1. 打开终端显示的网址，进入**评估**。勾选 `qwen-plus` 和 `qwen3-max` 两份报告，点击**对比**。
2. 切换到**预测对比**，选择 **IFEval** 和子集 `default`。
3. 保持默认阈值 0.99，将 `qwen-plus` 设为**高于**，`qwen3-max` 设为**低于**。在这两份示例报告中，筛选后只剩编号 8 的样本。比较两封信的大小写，再查看两份回答的评分。

如果列表为空，确认当前目录下存在 `examples/viz/qwen-plus/reports`。下文的报告列表、评测结果和模型对比截图来自这两份示例报告。

## 功能介绍

### 仪表盘

打开**看板**。如果没有看到预期的结果，在顶部输入包含各次运行结果的根目录，点击**扫描**。页面顶部显示评测总数、压测记录数、已评估模型数和最近运行时间。

在**评测**中按模型或基准名称搜索。展开一行，查看同一指标在历次运行中的变化。下图用模拟数据展示了 Model A 在 ARC 上的 16 次得分，最近一次从 89% 升至 93%，增加了 4 个百分点。

![展开 Model A 的 ARC 记录，查看历史得分和本次变化](https://sail-moe.oss-cn-hangzhou.aliyuncs.com/yunlin/images/evalscope/doc/1_51/dashboard-zh.webp)

要比较特定的两次运行，勾选历史记录旁的复选框，点击底部的**对比**。切换页签或搜索会保留选择，重新扫描或更换目录会清空选择。压测结果请在[性能页面](#压测结果对比)单独比较。

### 评测报告列表

进入**评估**，可以按模型和数据集筛选，或按模型分组。点击一行打开报告。选中一份报告可查看 HTML 报告，选中两份或更多报告可比较得分。

![选中 qwen-plus 和 qwen3-max，点击右下角的对比按钮](https://sail-moe.oss-cn-hangzhou.aliyuncs.com/yunlin/images/evalscope/doc/1_51/reports-zh.webp)

### 单模型评测详情

在报告左侧选择数据集，再切换评测结果、结果诊断或样本详情。切换时会保留当前数据集。

#### 评测结果

先看子集得分和样本数。若报告记录了耗时和用量，还可以查看平均延迟、首个 Token 延迟（TTFT）和输入输出 Token 总数。下图展示了 `qwen-plus` 在 IFEval 上的结果。

![IFEval 的四项子集指标和本次运行的耗时与用量](https://sail-moe.oss-cn-hangzhou.aliyuncs.com/yunlin/images/evalscope/doc/1_51/results-zh.webp)

#### 结果诊断

打开问题列表，选择一个问题，查看对应的样本或工具调用步骤。没有诊断结果时，可直接生成基础分析，无需重跑评测。详见[评测诊断](../user_guides/diagnosis.md)。

#### 样本详情

选择子集后，使用左右箭头逐条查看。先对照用户问题、模型回答和标准答案，再展开得分详情，检查模型输出如何被判分。图片可点击放大。有 [Agent 轨迹](../user_guides/agent/index.md)的样本还可以展开每一步，查看工具参数、返回值和耗时。

#### 数据集导航

切换左侧数据集后，检查当前子集和样本编号。不同数据集里的同一编号通常对应不同问题。

### 多模型对比

#### 得分对比

雷达图展示模型在不同基准上的表现。下方表格每行是一份报告，每列是一个数据集的指标。选择**绝对分数**查看原始得分，或选择**相对基准**并指定一份参考报告，查看其他报告与它相差多少。

![以 qwen-plus 为基准比较四个数据集的得分](https://sail-moe.oss-cn-hangzhou.aliyuncs.com/yunlin/images/evalscope/doc/1_51/scores-zh.webp)

#### 预测对比

选择两到三份报告共有的数据集和子集。每个模型可以独立设置筛选条件。例如，按[快速体验](#快速体验)中的条件筛选，可以看到同一条指令下两个模型的回答和评分。清除筛选后可继续浏览其他样本。

![IFEval 编号 8 的回答对比，左侧得分为 100%，右侧为 0%](https://sail-moe.oss-cn-hangzhou.aliyuncs.com/yunlin/images/evalscope/doc/1_51/predictions-zh.webp)

#### 模型管理

在左侧**已选报告**中添加报告。得分对比使用全部已选报告，预测对比一次可勾选其中的两到三份。

### 评测基准浏览

进入**基准测试**，按任务类型或标签筛选。输入 `gsm8k`，点击对应卡片，查看任务说明、样本数和评测指标。注意区分文本版 GSM8K 和需要图片输入的 GSM8K-V。

![搜索 gsm8k 后的基准目录，包含文本和多模态任务](https://sail-moe.oss-cn-hangzhou.aliyuncs.com/yunlin/images/evalscope/doc/1_51/benchmarks-zh.webp)

### 压测结果对比

进入**性能**，勾选要比较的压测记录，点击**对比**。先检查请求成功率，再对照相同输入和输出长度下的延迟与吞吐量。下图是三个模拟服务在不同并发数下的结果。

![请求延迟和首个 Token 延迟随并发数增加而变化](https://sail-moe.oss-cn-hangzhou.aliyuncs.com/yunlin/images/evalscope/doc/1_51/latency.webp)

![每秒请求数与每秒生成的 Token 数在并发数达到 8 后趋于平稳](https://sail-moe.oss-cn-hangzhou.aliyuncs.com/yunlin/images/evalscope/doc/1_51/throughput.webp)

图中并发数从 8 增加到 16 时，吞吐量几乎没有增加，延迟却继续上升。要复现自己的并发测试，参见[压测快速开始](../user_guides/stress_test/quick_start.md)。

### 在线评测与压测

Web 界面支持直接提交评测和压测任务，无需命令行操作。

#### 模型连接

评测和压测共用模型连接。选择 **API 类型**，然后填写对应服务的模型名称、API URL 和 API Key。

| API 类型 | API URL 示例 | 支持的任务 |
|----------|--------------|------------|
| OpenAI-compatible | `http://localhost:8000/v1` | 评测、压测 |
| OpenAI Responses | `https://api.openai.com/v1` | 评测、压测 |
| Anthropic Messages | `https://api.anthropic.com` 或 `https://api.anthropic.com/v1/messages` | 评测、压测 |
| Local Transformers | 无需填写 API URL | 压测 |

使用 DashScope 的 Anthropic 兼容端点时，选择 **Anthropic Messages**，API URL 填写 `https://dashscope.aliyuncs.com/apps/anthropic`。安装 `evalscope[service]` 时会一并安装 Anthropic SDK。

进入**任务**，选择**模型评估**或**性能测试**。下图用本地接口举例。请将模型名称和地址换成服务实际提供的值。

![任务工作区的模型连接和评测配置](https://sail-moe.oss-cn-hangzhou.aliyuncs.com/yunlin/images/evalscope/doc/1_51/tasks-zh.webp)

#### 评测任务

填好模型连接后，搜索数据集或粘贴用逗号分隔的名称。点击「开始评估」默认在每个子集试跑 5 条。可以改为按条数、按比例或全部样本。条数填 1 只取一条，比例填 100 则取整个子集。

- 「更多参数」按用途分组。控件和 JSON 编辑同一份参数，保存、预览或启动前需应用或取消编辑。生成参数留空时采用对应模型协议的默认配置。
- 可直接启动，也可以先点「查看生效配置」核对服务端解析后的脱敏摘要。预览不调用模型、不连接沙箱。启动时服务端会重新校验。
- 「执行环境」只列出所选基准共同支持的选项。HumanEval 可选择沙箱或明确选择评测服务主机。主机执行没有沙箱隔离。MBPP 必须选择沙箱。自定义基准的执行要求无法识别时，启动前请自行核实。
- DeepSWE 和 Claw-Eval 使用各自管理的 Docker 环境，启动前需选择 Docker。
- Terminal-Bench 使用独立的 Harbor 执行环境。为每个版本单独选择环境，Harbor 的 E2B 连接由服务端配置。
- 使用[远程 E2B](../user_guides/sandbox.md) 时，可沿用服务端配置或自定义 API 地址和域名。目标与服务端默认连接不同时需要填写临时密钥。

启动后自动进入详情，可查看进度、日志和报告。刷新可恢复监控，返回创建页可沿用草稿并行启动另一条任务。「任务」菜单显示运行中的任务和当前服务最近启动的 20 条记录，按时间倒序排列。CLI 结果仍在原有归档中。

**配置存储变更**　旧版连接、草稿和模板需重新配置。新版不读取或删除浏览器中的旧数据，其中可能仍有已保存的密钥。新版草稿和模板会恢复明确选择的执行环境，包括主机执行。刷新后请重新填写临时密钥和自定义 JSON 扩展参数。只有主动保存到当前浏览器的模型连接密钥可以恢复。

#### 压测任务

压测任务页面提供配置表单和任务监控面板：

- **配置表单**：填写模型连接信息和压测参数后提交任务。
- **任务监控**：实时显示压测进度和日志，任务完成后可直接查看压测报告。

```{note}
在线评测和压测功能的详细配置说明，请参考[评测快速开始](basic_usage.md)和[压测快速开始](../user_guides/stress_test/quick_start.md)。
```
