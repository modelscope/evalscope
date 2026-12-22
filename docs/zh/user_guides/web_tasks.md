# 在 WebUI 中创建任务

[启动 WebUI](../get_started/visualization.md#安装与启动) 后，在**任务**中选择**模型评估**或**性能测试**。两者可以共用模型连接。首次接入模型服务时，可以先[试跑 5 道题](#试跑模型评估)。

## 估算评测费用

1.16.0 暂不支持费用估算。要使用此功能，请[从主分支安装并构建前端](../get_started/installation.md)。

1. 在**基准测试 → 费用估算**中选择评测集。点击**只看已选**查看清单。
2. 选择价格预设，或填写服务商的币种和每百万 Token 单价。按实际配置设置缓存命中率、Thinking 和重复次数。展开单项可调整每题的输入、输出长度。
3. 查看总费用和分项明细。下图中 9 项评测共 5,140 条样本，按每百万输入 Token 3 元、输出 Token 12 元计算，预计花费 121.79 元。

![查看九项评测的单题用量、总 Token 数和预计费用](https://sail-moe.oss-cn-hangzhou.aliyuncs.com/yunlin/images/evalscope/doc/webui/20261221-b9926e99/budget-zh.webp)

在**更多设置**中将**取样方式**改为**按条数**，每个子集取 50 条。这里每项只有一个子集，取样后共 450 条，预计花费 10.82 元。

![按子集取样后，核对样本数和预计费用的变化](https://sail-moe.oss-cn-hangzhou.aliyuncs.com/yunlin/images/evalscope/doc/webui/20261221-b9926e99/limit-zh.webp)

取样上限按子集计算。缺少子集题量时，页面按总题量估算。裁判调用沿用相同单价，按无缓存计算。工具、沙箱和部分媒体生成费用另计。点击**导出 CSV** 可保存明细。

```{important}
**配置评测**会带入所选数据集、全局取样设置和重复次数。若选择了全部样本，任务也会跑全量。单项用量、价格和 Thinking 估算开关仅用于估算。提交前请核对取样范围和模型配置。
```

## 试跑模型评估

在**任务 → 模型评估**中，以兼容 OpenAI 的服务为例。

1. 选择 **OpenAI-compatible**，填写服务接受的模型名、基础地址（如 `http://localhost:8000/v1`）和所需的 API Key。`localhost` 指运行 EvalScope 的机器。任务显示名仅用于标识任务。
2. 只选 `gsm8k`，按条数取 5 条，重复 1 次。新表单默认每个子集取 5 条，草稿、模板和费用估算可能带入其他值。
3. 点击**查看生效配置**，确认模型、样本量、重复次数、评分方式和执行环境。预览不会调用模型或连接沙箱。
4. 点击**开始评估**。服务会再次校验配置，使用付费接口会产生费用。完成后打开报告，查看 GSM8K 的 `main` 子集是否有 5 条评分。

在**高级设置**中，采样温度留空表示沿用服务默认值，填 `0` 则指定温度为零。编辑 JSON 后需应用或取消更改。

下图的任务选了 6 个评测集，每个子集最多取 100 条。常用配置可以保存为模板。

![任务页中的六个评测集、每子集样本量和生效配置](https://sail-moe.oss-cn-hangzhou.aliyuncs.com/yunlin/images/evalscope/doc/webui/20261221-b9926e99/tasks-zh.webp)

### 模型连接与密钥

| 接口类型 | 模型服务地址示例 | 支持的任务 |
|---|---|---|
| OpenAI-compatible | `http://localhost:8000/v1` | 评估、压测 |
| OpenAI Responses | `https://api.openai.com/v1` | 评估、压测 |
| Anthropic Messages | `https://api.anthropic.com` 或 `https://api.anthropic.com/v1/messages` | 评估、压测 |
| Local Transformers | 在服务端加载本地模型，无需 URL 或密钥 | 压测 |

使用 DashScope 的 Anthropic 兼容端点时，选择 **Anthropic Messages**，填写 `https://dashscope.aliyuncs.com/apps/anthropic`。`evalscope[service]` 已包含 Anthropic SDK。

浏览器只会恢复你主动保存的密钥。**密钥以明文保存，请勿在共享设备上保存。** 刷新后需重新填写临时密钥和自定义 JSON 扩展参数。旧版连接、草稿和模板需重新配置，旧数据中的密钥不会自动删除。

### 需要运行代码的任务

表单只显示所选基准都支持的执行环境。没有共同选项时，请拆分任务。草稿和模板会恢复上次选择的环境，包括主机执行。

- HumanEval 可选沙箱或服务主机。**在主机上执行生成的代码没有沙箱隔离。** MBPP 必须使用沙箱。自定义基准需确认其执行要求。
- DeepSWE 和 Claw-Eval 自行管理 Docker 环境，启动前需选 Docker。
- Terminal-Bench 的每个版本需单独选择 Harbor 环境。Harbor 的 E2B 连接由服务端配置。
- [远程 E2B](sandbox.md) 支持服务端默认配置或自定义 API 地址和域名。更换连接目标时需要临时密钥。

## 创建性能测试

在**任务 → 性能测试**中选择模型连接和测试数据集。闭环模式限制并发数，开环模式按指定速率发送请求，不限制并发数。

下图的闭环测试将并发数设为 `1,2,4,8,12`，总请求数设为 `64,128,256,256,256`。两组数按顺序配对，五档共计划发送 960 个测试请求。输出上限为 128 Token，推理 Token 是否计入上限取决于模型服务。

![闭环压测的五档并发、各档请求数和最大输出长度](https://sail-moe.oss-cn-hangzhou.aliyuncs.com/yunlin/images/evalscope/doc/webui/20261221-b9926e99/perfForm-zh.webp)

核对配置后点击**开始性能测试**。首次测试可以只留一档，完成后在[运行明细](stress_test/quick_start.md#web-dashboard)检查回答是否截断。多档结果可[对比延迟和吞吐量](../get_started/visualization.md#压测结果对比)。

## 跟踪任务与查看报告

提交后，任务详情页会显示进度、日志和报告。刷新页面可继续查看，返回创建页可复用草稿并行启动其他任务。

**任务**菜单列出运行中的任务和当前服务最近启动的 20 条记录。更早的报告和命令行生成的结果，可在**评估**或**性能**页扫描对应的输出目录查看。
