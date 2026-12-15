![EvalScope Logo](_static/images/evalscope_logo.png)

<br>

# 欢迎来到 EvalScope 中文教程！

## 上手路线

第一次使用？[安装 EvalScope](get_started/installation.md) 后，按[快速上手](get_started/basic_usage.md)评测 5 道 GSM8K 数学题，再[打开仪表盘](get_started/visualization.md)查看每道题的回答和评分。

也可以先读[简介](get_started/introduction.md)，或按需要选择教程。

- **比较模型**。用[竞技场](user_guides/arena.md)对比同一道题的回答，或选择[其他评测后端](user_guides/backend/index.md)。
- **测试推理服务**。通过[性能压测](user_guides/stress_test/index.md)查看不同并发下的延迟和吞吐量。
- **使用自己的数据或模型**。查看[自定义数据集](advanced_guides/custom_dataset/index.md)的文件格式，或[接入自定义模型](advanced_guides/custom_model.md)。
- **使用其他工具**。浏览[第三方工具目录](third_party/index.md)，例如 [ToolBench](third_party/toolbench.md)，或参考[最佳实践](best_practice/index.md)中的 [Swift 集成示例](best_practice/swift_integration.md)。

:::{toctree}
:hidden:
:caption: 🚀 快速开始

get_started/introduction.md
get_started/installation.md
get_started/basic_usage.md
get_started/visualization.md
get_started/parameters.md
get_started/supported_dataset/index.md
get_started/faq.md
:::

:::{toctree}
:hidden:
:caption: 🔧 教程
user_guides/backend/index.md
user_guides/stress_test/index.md
user_guides/aigc/index.md
user_guides/systemone.md
user_guides/arena.md
user_guides/sandbox.md
user_guides/agent/index.md
user_guides/diagnosis.md
user_guides/service.md
user_guides/project_eval.md
:::

:::{toctree}
:hidden:
:caption: 🛠️ 进阶教程
advanced_guides/collection/index.md
advanced_guides/custom_dataset/index.md
advanced_guides/custom_model.md
advanced_guides/add_benchmark.md
:::

:::{toctree}
:hidden:
:caption: 🧰 扩展评测基准

third_party/index.md
:::

:::{toctree}
:hidden:
:caption: 📖 最佳实践

best_practice/index.md
:::

:::{toctree}
:hidden:
:caption: 🧪 基准测试结果
experiments/benchmark/index.md
experiments/speed_benchmark/index.md
:::

:::{toctree}
:hidden:
:caption: 🌟 博客
blog/index.md
:::
