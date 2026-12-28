# 对比两次评测

即使总分没变，新模型也可能改对了一批题，又答错了另一批。用已有报告找出这两批题，无需重新评测或调用模型。

## 在网页上找出退化题

1. [打开示例报告](../get_started/visualization.md#快速体验)，勾选 `qwen-plus` 和 `qwen3-max`，点击**对比**。
2. 在**分数对比**中选择**相对基准**，将 `qwen-plus` 设为基准。点击 `qwen3-max` 在 IFEval 上的 **-10 pp**。
3. 展开**同题变化**后，10 道题中有 8 道两次都对，1 道两次都错，1 道由对转错。点击**由对转错**，对照两份回答。点击回答上方的题号可以打开原报告。
4. 需要排查时，在**退化题诊断**中查看已有线索。没有分析结果时，点击**生成基础分析**。需要模型解释时，先了解[分析范围和费用](diagnosis.md)。

表格展示报告原始指标的分差。**同题通过率**只统计两次都有明确成败判定的共同题目，数值可能和表格不同。题号可以不同。遇到评分版本不一致、题目重复且无法区分等情况，页面会说明原因。仍可切换到**预测对比**浏览回答。

## 按分数浏览多份报告

### 得分对比

**绝对分数**显示原始得分。切换到**相对基准**，选择一份报告作为基准，表格会显示其余模型与它相差多少个百分点（pp）。

![按评测集查看相对 model-A 的分差，用雷达图比较三个模型的表现](https://sail-moe.oss-cn-hangzhou.aliyuncs.com/yunlin/images/evalscope/doc/webui/20261221-b9926e99/scores-zh.webp)

### 预测对比

选择两到三份报告共有的数据集和子集。点击**有分歧**，仅保留至少一个模型达到阈值、另一个低于阈值的样本。只看从阈值以上跌到阈值以下的题，给基准模型选**高于**，给新模型选**低于**。

![FormatQA 的 100 条样本中有 52 条评分有分歧，当前订单仅 model-C 通过](https://sail-moe.oss-cn-hangzhou.aliyuncs.com/yunlin/images/evalscope/doc/webui/20261221-b9926e99/predictions-zh.webp)

这道题要求返回 JSON。`"168"` 和 `"true"` 都是字符串，只有 model-C 同时返回了数字 `168` 和布尔值 `true`。

筛选区显示各模型在已评分样本中的达标率，回答上方显示当前题目的得分。缺失分数不参与比较。调整阈值只影响筛选结果。

### 模型管理

在左侧**已选报告**中添加报告。分数对比包含全部已选报告，预测对比每次可选两到三份。

## 用命令行和 Python 对比

在 EvalScope 仓库根目录运行这条命令，比较自带的两份 IFEval 报告。

```bash
evalscope analyze \
  --baseline-dir examples/viz/qwen-plus \
  --run-dir examples/viz/qwen3-max \
  --benchmark ifeval
```

```text
ifeval | qwen-plus -> qwen3-max
Pass rate 90.00% -> 80.00% (-10.00 pp)
Common: 10  Excluded: 0
Fixed: 0  Regressed: 1
Regressed examples: default/8
```

这 10 道题中，没有题由错变对（`Fixed`），有 1 道由对变错（`Regressed`）。在[预测对比](../get_started/visualization.md#快速体验)中查看 `default` 子集的样本 8，可以看到题目要求全小写，`qwen3-max` 在署名 `[Your Name]` 中用了大写字母。

命令行每类最多列出 5 条，编号来自新模型的报告。用 Python 查看全部变化，以及同一道题在两份报告中的编号。

```python
from evalscope.analysis import compare_runs

result = compare_runs(
    'examples/viz/qwen-plus',
    'examples/viz/qwen3-max',
    benchmark='ifeval',
)
print(result.fixed, result.regressed)
```

## 对比自己的评测结果

将 `--baseline-dir` 换成基准模型的运行目录，`--run-dir` 换成新模型的运行目录，例如 `outputs/20261116_120000`。每个目录应包含一次评测的配置和逐题评分。只有一个数据集时可以省略 `--benchmark`。

**先看比较了多少题。** `Common` 是两边都能判定成败的共同题目数，只有这些题参与通过率计算。`Excluded` 包括只出现在一边或成败未知的题。重复采样按相同采样序号逐次比较。只重评部分子集时，以本次报告列出的子集为准。如果排除的题很多，先用[评测诊断](diagnosis.md)检查缺失和评分异常。

目前支持单轮文本题，可以比较同一模型的不同版本。题目顺序可以不同，子集和题目内容需要一致。如果比较中断，请先核对参考答案、评测版本、生成和评分设置，以及本次评测用到的插件版本。

如果提示评分版本不同或无法核实，请在同一版本的 EvalScope 中分别用 `--use-cache <原运行目录> --rerun-review` 重新评分，再做比较。

## 按业务占比比较

点击 IQuiz 的分差，展开**子集表现与业务权重**。将 IQ 设为 8、EQ 设为 2，点击**应用权重**。按题数统计的通过率从 85% 降到 80%，按业务占比计算则从 94% 降到 92%。两种算法下，变化的题目完全相同。

用 Python 复现同一个结果。

```python
from evalscope.analysis import compare_runs

result = compare_runs(
    'examples/viz/qwen-plus',
    'examples/viz/qwen3-max',
    benchmark='iquiz',
    subset_weights={'IQ': 80, 'EQ': 20},
)
print(f'{result.delta * 100:+.2f} pp')
```

示例中两个模型的 IQ 题通过率相同，EQ 题相差 10 个百分点。两类题数量相同，按题数计算新模型低 5 个百分点，按业务占比计算低 2 个百分点。每个子集都需要正权重和可比较的题目。

## 检查不同种子下的收益

将下面的路径替换为自己的评测目录。每个种子提供一对结果，基准在前，新模型在后。

```python
from evalscope.analysis import compare_replicates

result = compare_replicates({
    'seed1': ('outputs/base-1', 'outputs/new-1'),
    'seed2': ('outputs/base-2', 'outputs/new-2'),
}, benchmark='gsm8k')
print(result.wins, result.ties, result.losses)
print(f'{result.mean_delta * 100:+.2f} pp')
```

所有运行使用同一批成败已知的题目，每个种子在平均分差中占相同权重。平均分差为正时，也要看有多少次退步。用 `result.pairs` 查看各次结果。

## 验证开发集能否选对模型

用历史结果复盘一次选模。每个候选模型提供两个评测目录，依次为开发集和独立验收集。两个目录必须对应同一个模型版本。将 `reference` 设为不做选模时原本会使用的模型。

```python
from evalscope.analysis import validate_model_selection

result = validate_model_selection({
    'base': ('outputs/base-dev', 'outputs/base-test'),
    'new': ('outputs/new-dev', 'outputs/new-test'),
}, benchmark='gsm8k', reference='base')
print(result.shared_model_configs)
print(result.development.winners)
print(f'{result.gain_over_reference * 100:+.2f} pp')
print(f'{result.regret * 100:.2f} pp')
```

**先核对模型版本。** 如果 `shared_model_configs` 列出了候选名称，说明保存的模型配置无法区分这些候选。例如，两个 LoRA 可能只记录了相同的基座名。请用训练记录确认开发集和验收集的检查点配对无误，再解读分差。

`gain_over_reference` 表示开发集选出的模型在验收集上比原方案提高了多少，负数表示退步。`regret` 表示它与候选模型中最高验收分的差距，越小越好。开发集并列第一时，取并列模型的验收成绩均值。

请在实验前划分数据，保留验收集用于复核。工具会检查重复题目和已标记的同源题，无法自动识别所有改写题。
