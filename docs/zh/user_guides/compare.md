# 对比两次评测

新模型改对了哪些题？哪些原本能答对的题又错了？用 `evalscope analyze` 对比两次评测，即使总分没变，也能看到这两类题。对比只读取已有结果，不调用模型。

## 找到退步的题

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

如果业务中 IQ 题占 80%、EQ 题占 20%，可以按这个比例重新计算通过率。用示例中的 IQuiz 结果试算。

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

示例中两个模型的 IQ 题通过率相同，EQ 题相差 10 个百分点。两类题数量相同，按题数计算新模型低 5 个百分点，按业务占比计算低 2 个百分点。每个子集都需要正权重和可比较的题目。权重只改变综合通过率，逐题结果保持不变。

## 检查不同种子下的收益

将下面的路径替换为自己的评测目录。每个种子提供一对结果，基准在前，新模型在后。不同种子下，基准和新模型各自的模型标识及检查点应保持一致。若调换顺序或更换模型版本，比较会报错。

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
