# 👍 贡献基准评测

如果已有题目和标准答案，想直接评测模型，可以先用[自定义数据集](custom_dataset/index.md)。如果任务需要专门的数据转换、答案提取或评分规则，可以注册新的基准。

下面把同一道题分别作为简答题和选择题，使用固定回答验证两个适配器。只需安装 EvalScope，无需下载模型或上传数据。首次运行请按顺序完成第 1 到 4 步。已有项目可以直接查看[基准评测文档生成](#5-基准评测文档生成)。

## 1. 准备基准评测数据集

在工作目录下创建 `demo_data/default_test.jsonl`，写入下面一行。`default` 是子集名，`test` 是评测划分。简答题使用 `answer`，选择题使用 `letter`。

```json
{"question":"What is 2 + 2?","answer":"4","options":["3","4","5"],"letter":"B"}
```

## 2. 创建文件结构

在 `demo_data` 旁新建 `demo_eval.py`，将下方三个 Python 代码块依次放入同一个文件。示例名称 `demo_sum_text` 和 `demo_sum_choice` 只用于本地验证。注册自己的基准时请使用未被占用的名称，避免与 `gsm8k` 等内置基准冲突。

## 3. 编写评测逻辑

### 通用文本推理

`record_to_sample` 把题目放入 `input`，把用于评分的答案放入 `target`。这里让模型直接返回数字。`load_from_disk` 使用 EvalScope 内置的本地文件加载器读取 JSONL。

```python
from typing import Any

from evalscope import TaskConfig, run_task
from evalscope.api.benchmark import BenchmarkMeta, DefaultDataAdapter, MultiChoiceAdapter
from evalscope.api.dataset import DatasetDict, Sample
from evalscope.api.model import ModelOutput
from evalscope.api.registry import register_benchmark


DESCRIPTION = """## Overview

Check addition with a fixed answer format.

## Task Description

- **Task Type**: {task}
- **Input**: {question}
- **Output**: {answer}
- **Domain**: Arithmetic

## Key Features

One local question with a known answer.

## Evaluation Notes

Accuracy compares the extracted answer with the reference.
"""


@register_benchmark(BenchmarkMeta(
    name='demo_sum_text',
    pretty_name='Addition (text)',
    description=DESCRIPTION.format(task='Short answer', question='A sum', answer='A number'),
    dataset_id='demo_data',
    evaluation_version='v1.0',
    eval_split='test',
    metric_list=['accuracy'],
    prompt_template='{question} Reply with the number only.',
))
class SumTextAdapter(DefaultDataAdapter):
    def load_from_disk(self, **kwargs: Any) -> tuple[DatasetDict, DatasetDict | None]:
        return super().load_from_disk(use_local_loader=True)

    def record_to_sample(self, record: dict[str, Any]) -> Sample:
        return Sample(input=record['question'], target=record['answer'])
```

### 多项选择

`MultiChoiceAdapter` 会按选项顺序添加字母，并从模型回答中提取对应字母。本例中的 `4` 是第二项，因此评分时要用 `B`。

```python
@register_benchmark(BenchmarkMeta(
    name='demo_sum_choice',
    pretty_name='Addition (choice)',
    description=DESCRIPTION.format(task='Multiple choice', question='A sum with options', answer='A letter'),
    dataset_id='demo_data',
    evaluation_version='v1.0',
    eval_split='test',
    metric_list=['accuracy'],
    prompt_template='{question}\n{choices}\nReply with ANSWER: followed by one of {letters}.',
))
class SumChoiceAdapter(MultiChoiceAdapter):
    def load_from_disk(self, **kwargs: Any) -> tuple[DatasetDict, DatasetDict | None]:
        return super().load_from_disk(use_local_loader=True)

    def record_to_sample(self, record: dict[str, Any]) -> Sample:
        return Sample(input=record['question'], choices=record['options'], target=record['letter'])
```

### 关键差异说明

简答题比较模型给出的数字和 `answer`，选择题比较提取到的字母和 `letter`。若模型会输出推理过程，可参考 [GSM8K 的答案提取](https://github.com/modelscope/evalscope/blob/main/evalscope/benchmarks/gsm8k/gsm8k_adapter.py)。需要按学科划分子集或提供示例时，参考 [MMLU-Pro](https://github.com/modelscope/evalscope/blob/main/evalscope/benchmarks/mmlu_pro/mmlu_pro_adapter.py)。

## 4. 运行评测

将以下代码追加到文件末尾。两次运行分别固定模型回答和输出目录，重复执行会覆盖示例结果。

```python
for name, reply in [('demo_sum_text', '4'), ('demo_sum_choice', 'ANSWER: B')]:
    run_task(TaskConfig(
        model=name,
        eval_type='mock_llm',
        model_args={'custom_outputs': [ModelOutput.from_content(model=name, content=reply)]},
        datasets=[name],
        work_dir=f'outputs/{name}',
        no_timestamp=True,
    ))
```

```bash
python demo_eval.py
```

两项任务都应显示 `Num=1`、`Accuracy=100%`。把第二条回答改为 `ANSWER: A` 再运行，选择题应变成 0 分，简答题不变。可在 `outputs/demo_sum_choice/reviews/` 中核对提取的答案。这里验证的是题目映射和评分逻辑，评测真实模型时请替换模型配置并移除固定回答。

## 5. 基准评测文档生成

准备贡献基准时，先按[贡献指南](https://github.com/modelscope/evalscope/blob/main/CONTRIBUTING.md)准备源码环境。将适配器放在 `evalscope/benchmarks/<name>/<name>_adapter.py`，将试跑逻辑放在独立测试中。公开基准需要其他人能访问的数据源，可参考[数据集上传教程](https://www.modelscope.cn/docs/datasets/create)。

在 `BenchmarkMeta` 中显式声明初始 `evaluation_version`，为 `description` 提供英文 Markdown，依次包含 `## Overview`、`## Task Description`、`## Key Features`、`## Evaluation Notes`。下方命令会刷新索引、下载所选数据并统计样本、调用翻译服务并生成页面。请先配置翻译服务密钥，确认允许下载和调用，再把 `your_benchmark` 改为实际注册名。

```bash
pip install -e '.[docs]'
make docs-pipeline BENCHMARK=your_benchmark FORCE=1
```

检查生成的中英文页面与元数据差异。已有元数据时可用 `make docs-generate` 重新渲染页面，请勿手改生成文件。

## 6. 提交PR

给新基准添加覆盖正确和错误回答的测试。运行相关测试和仓库提交检查，核对完整差异后由贡献者本人提交 PR。

## 基础概念

### 适配器类型

用 `DefaultDataAdapter` 处理开放式回答，用 `MultiChoiceAdapter` 处理固定选项。更多基类与钩子见[适配器源码](https://github.com/modelscope/evalscope/tree/main/evalscope/api/benchmark/adapters)。

### DataAdapter架构和调用流程

加载数据时将每一条记录转成 `Sample`，推理后从回复中提取答案，再逐题评分并聚合。排查错误时，先对照 `predictions/` 中的原始回复和 `reviews/` 中的评分，再看 `reports/` 的汇总结果。

### 核心数据结构

#### 1. Sample对象

输入、参考答案、选项和样本元数据。

#### 2. TaskState对象

保存单次推理所用的样本、消息与模型输出。

#### 3. ModelOutput对象

包含模型返回的候选回答。

#### 4. Score对象

记录单题的指标值和提取后的答案。

#### 5. SampleScore对象

把单题得分与样本 ID 关联。

#### 6. AggScore对象

记录指标的汇总值、聚合方式和有效样本数。

#### 7. DatasetDict对象

按子集名称组织样本。

### DataAdapter核心方法详解

基于上述调用流程，以下是需要用户实现或可选重写的关键方法：

#### 必须实现的方法

1. **`record_to_sample(record: Dict[str, Any]) -> Sample`**
   - **作用**：将原始数据记录转换为标准Sample对象
   - **输入**：数据集中的原始记录字典
   - **输出**：标准化的Sample对象
   - **示例**：
   ```python
   def record_to_sample(self, record: Dict[str, Any]) -> Sample:
       return Sample(
           input=record['question'],
           target=record['answer'],
           metadata={'reasoning': record.get('explanation', '')}
       )
   ```

#### 可选实现的方法

2. **`sample_to_fewshot(sample: Sample) -> str`**
   - **作用**：将样本转换为few-shot示例字符串
   - **输入**：Sample对象
   - **输出**：格式化的few-shot示例文本
   - **调用时机**：构建few-shot提示时

3. **`extract_answer(prediction: str, task_state: TaskState) -> str`**
   - **作用**：从模型原始输出中提取最终答案
   - **输入**：模型预测文本和任务状态
   - **输出**：提取的答案字符串
   - **调用时机**：计算指标前的答案清理

4. **`format_prompt_template(sample: Sample) -> str`**
   - **作用**：格式化基础提示模板
   - **输入**：Sample对象
   - **输出**：格式化的提示文本
   - **默认实现**：使用`prompt_template.format(question=sample.input)`

5. **`format_fewshot_template(fewshot: str, sample: Sample) -> str`**
   - **作用**：格式化包含few-shot的提示模板
   - **输入**：few-shot示例字符串和Sample对象
   - **输出**：完整的few-shot提示
   - **默认实现**：使用`few_shot_prompt_template.format()`

6. **`sample_filter(sample: Sample) -> bool`**
   - **作用**：过滤数据集样本
   - **输入**：Sample对象
   - **输出**：是否保留该样本
   - **默认实现**：返回True（保留所有样本）

### 钩子方法系统

DataAdapter提供了钩子方法系统，支持在关键节点插入自定义逻辑：

#### 推理阶段钩子
- **`_on_inference_start(model, sample)`**：推理开始前
- **`_on_inference(model, sample)`**：执行推理
- **`_on_inference_end(model, sample, model_output, output_dir)`**：推理结束后

#### 报告生成钩子
- **`_on_generate_report(scores, model_name)`**：生成报告
- **`_on_generate_report_end(report, output_dir)`**：报告生成后

### 接入 LLM Judge Benchmark

使用者通过 [Judge 参数](../get_started/parameters.md#judge参数) 中的 typed `judge` 配置启用判别：

```python
from evalscope import TaskConfig

TaskConfig(
    model='MODEL_UNDER_TEST',
    datasets=['your_benchmark'],
    judge={
        'strategy': 'llm',
        'models': {'model_id': 'JUDGE_MODEL', 'api_url': 'OPENAI_COMPATIBLE_URL', 'api_key': 'API_KEY'},
    },
)
```

对于 adapter 开发者，judge 的 I/O 统一由 `evalscope.api.judge` 处理；不要在 adapter 中调用 `self.llm_judge.judge()`，也不要自行解析模型回复。

1. 声明 `scoring_policy`：规则评分没有意义时使用 `JUDGE_ONLY`；规则评分仍可用、但 `auto` 应使用 Judge 时使用 `JUDGE_DEFAULT`；`auto` 应保留规则评分时使用 `RULE_DEFAULT`。
2. 实现 adapter 唯一的入口 `judge_definition(context)`。普通的单 verdict 任务返回带有 Pydantic verdict schema 的 `JudgeDefinition.labels(...)` 或 `JudgeDefinition.numeric(...)`。这些 helper 会追加 JSON 输出要求，并将 prompt、schema 与指标映射保持在同一处。
3. 对 rubric、多 claim 或分阶段任务，定义 Pydantic verdict schema 和 `OutputContract`，然后返回 `JudgeDefinition.workflow(cases=..., request=..., reduce=...)`。只有工作流需要时才传入 `expand=...`、`fallback=...` 或 `finalize=...`。这些 callback 可以嵌套在 `judge_definition()` 中，也可以作为 adapter 的私有 helper，但必须由返回的 definition 持有，不能再作为 adapter hook 暴露。自定义 request 中应追加 `case.output_contract.instruction()`；仅当官方固定 JSON 要求与 schema 完全一致时才可保留官方格式。通过 `CaseVerdict.metadata` 传递上下文，不要把状态编码到 `case_id`。
4. 当确定性的规则无需调用模型即可判定样本时，返回 `JudgeDefinition.skip(score, reason='...')`。`reason` 为必填字段，会以 `Score.metadata['judge_skip_reason']` 及 `Score.metadata['judge_skipped'] = True` 保存；Web review 面板会将其标为规则直接判分，而非 LLM verdict。
5. 添加 scripted judge 测试，覆盖有效 JSON verdict、错误 JSON/自然语言回复和 transport error。无效 Judge 回复会从指标中排除，不会记为 0，executor 也不会自动纠错重试。

executor 负责请求调度、位置交换、重复次数、多 Judge quorum、聚合和 review 诊断；模型 transport 的重试策略由 `generation_config` 负责。

### 指标语义与主指标

报告不会猜测指标的含义。指标如何展示——名称、优化方向、单位、刻度与精度——统一来自
`evalscope/metrics/semantics/catalog.py` 中的集中目录；每个 benchmark 则声明自己的哪个指标承载结论。

**大多数新 benchmark 无需改动目录。** 复用已有规范指标名（`accuracy`、`f1`、
`exact_match`、`pass_rate` 等）时，语义已经声明好了：

```python
metric_list=['accuracy'],
```

有两种情况值得你添一行：

1. **产出多个指标或同一指标的多个变体时**：明确声明哪个指标身份是主指标。Selector 可以约束
   aggregation，也可以约束 `k`、`scope`、`threshold` 等结构化维度：

   ```python
   from evalscope.api.metric.semantics import MetricSelector

   metric_list=['precision', 'recall', 'f1', 'accuracy'],
   primary_metric=MetricSelector(name='f1', aggregation='mean'),
   ```

   仅产出一个非 diagnostic 指标身份时，它会被隐式选为主指标；若产出多个，则必须声明 selector，
   报告生成不会按列表顺序猜测。Selector 必须恰好匹配一个实际产出的指标身份，并且其名称必须在
   `metric_list` 中声明。

2. **引入新的规范指标名时**：在 `METRIC_DEFINITIONS` 中加一行，引用描述它的基线：

   ```python
   # evalscope/metrics/semantics/catalog.py
   METRIC_DEFINITIONS['my_new_score'] = MetricEntry(baseline='quality.accuracy.ratio')
   ```

各命名层应保持分离：

- `metric_list`、`Score.value` 与自定义 `AggScore.metric_name` 使用 `accuracy` 这类规范名称。
  少量旧别名会为兼容性自动迁移，但新 Adapter 不应继续增加别名。
- `AggScore` 分别保存 `metric_name`、`aggregation` 和 `dimensions`。不要把 `mean`、`pass@k`、
  threshold 或 scope 编码进指标名。
- Catalog 以规范指标名为键；聚合方式导致的含义差异写入 `AGGREGATION_SEMANTICS`，benchmark
  特有的同名冲突写入 `BENCHMARK_METRIC_OVERRIDES`。
- `Score.main_score_name` 在单样本中选取一个值，`BenchmarkMeta.primary_metric` 声明报告级
  主指标身份，`Report.primary_metric_identity` 持久化该身份。

修改 `primary_metric` 后，应运行 `make docs-update BENCHMARK="<name>" FORCE=1` 刷新自动生成的
元数据缓存，不要手工编辑 `_meta/*.json`。

未声明的指标会降级为 diagnostic，原样显示数值，不伪造方向与单位，并在日志中给出待补充的目录
条目。动态变体无需在目录中逐一枚举：`k`、问题类型、threshold、token range 等值应放入结构化
dimensions，并复用规范指标的语义。
