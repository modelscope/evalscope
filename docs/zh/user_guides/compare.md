# 对比两次评测

想知道换模型后哪些题答得更好、哪些题退步了？[打开示例报告](../get_started/visualization.md#快速体验)，在**评估**中勾选 `qwen-plus` 和 `qwen3-max`，点击**对比**。查看已有结果无需 API Key。

| 想做什么 | 从哪里开始 |
| --- | --- |
| 比较各数据集的得分 | [分数对比](#分数对比) |
| 找到新模型答错的题 | [回答对比 → 按答题结果](#找到新增错题) |
| 并排看三个模型，或自定义分数线 | [回答对比 → 按分数筛选](#按分数筛选) |
| 估算不同业务占比下的表现 | [分数对比 → 按业务占比计算得分](#按业务占比比较) |
| 检查已有回答是否满足新要求 | [追加检查](#给已有回答追加检查) |
| 比较技能更新前后的表现 | [对比 Agent 技能](#对比-agent-技能更新前后) |

## 分数对比

如果基准需要模型判分，两次评测请使用相同的 `judge.models`。若两个模型已经各自判分，可指定同一个裁判模型，分别加载原任务缓存并设置 `rerun_review=True`，复用已有预测重新评分。

**绝对分数**展示每份报告的原始得分。要看分差，切换到**相对基准**。表格包含所有已选报告，回答对比可以在左侧单独勾选两到三份。

将 `qwen-plus` 设为基准。查看 IFEval 这一列，`qwen-plus` 得分为 90%，`qwen3-max` 为 80%，相差 10 个百分点。点击 **-10 pp**，直接查看这两个模型在 IFEval 上的回答。

![分数对比中，IFEval 一列的分差为 -10 pp](https://sail-moe.oss-cn-hangzhou.aliyuncs.com/yunlin/images/evalscope/doc/webui/20261228-1bb2e998/compare-scores-zh.webp)

## 找到新增错题

进入**回答对比**后，页面会优先显示**新增答错**的题目。示例中的 10 道题有 8 道均正确、1 道均错误、1 道新增答错。题目要求整封信都用小写，右侧回答却在署名 `[Your Name]` 中用了大写字母。

![同一道题的两份回答，左侧全部小写，右侧署名中有大写字母](https://sail-moe.oss-cn-hangzhou.aliyuncs.com/yunlin/images/evalscope/doc/webui/20261228-1bb2e998/compare-outcomes-zh.webp)

- 想看改对了哪些题，选择**新增答对**。没有新增错题时，页面会优先显示改对的题。
- 想了解判分依据，展开**参考答案与评分详情**。点击任一回答上方的题号，可在原报告中打开该题。两边的题号可能不同。
- 想排查一批新增错题，选择**新增答错 → 查看诊断**，再[按问题类型定位样本](diagnosis.md)。

**按答题结果**适用于两份评分设置可核实且兼容的单轮文本评测。**同题通过率**只统计两次评测中都能判定成败的共同题目。分数表展示报告中的原始指标，两者的计算范围可能不同。

<span id="预测对比"></span>

## 按分数筛选

选择两到三个模型共有的数据集和子集。在 IFEval 的 `default` 子集上，保持阈值 0.99，点击**有分歧**，即可找到至少一个模型达到阈值、另一个低于阈值的题目。也可单独设置每个模型的筛选条件。

![按分数筛选后，IFEval 的 10 道题中有 1 道存在分歧](https://sail-moe.oss-cn-hangzhou.aliyuncs.com/yunlin/images/evalscope/doc/webui/20261228-1bb2e998/compare-scores-filter-zh.webp)

阈值只影响筛选，不改变评测结果。达标率只统计已评分的题目。选择三个模型或无法核实评分条件时，页面自动使用这种方式。无法唯一匹配的题目会跳过。多轮对话和 Agent 轨迹保留各自的上下文。

## 按业务占比比较

在**分数对比 → 相对基准**中展开**按业务占比计算得分**，选择 IQuiz。将 IQ 设为 80%、EQ 设为 20%，点击**应用权重**。按题数计算，两个模型的通过率分别为 85% 和 80%。按业务占比计算，结果为 94% 和 92%。点击**恢复默认**可回到原来的占比。

![IQuiz 按题数相差 5 个百分点，按业务占比相差 2 个百分点](https://sail-moe.oss-cn-hangzhou.aliyuncs.com/yunlin/images/evalscope/doc/webui/20261228-1bb2e998/compare-mix-zh.webp)

每个子集都要有可比题目，占比必须大于零，合计为 100%。权重仅用于本次试算，不修改原始报告。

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

示例中两个模型的 IQ 题通过率相同，EQ 题相差 10 个百分点。降低 EQ 的占比后，整体差距就缩小了。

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

本例改对 0 题（`Fixed`），新增答错 1 题（`Regressed`）。`default/8` 指新报告中 `default` 子集的第 8 题。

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

## 给已有回答追加检查

假设你的应用最多能显示 1,000 个字符。换模型后，有多少回答能完整显示？在仓库根目录运行下面的示例，直接检查已有回答，无需再次调用模型，也不会修改原始评分。

```python
from evalscope.analysis import analyze_feedback

report = analyze_feedback(
    'examples/viz/qwen3-max',
    baseline_dir='examples/viz/qwen-plus',
    benchmark='ifeval',
    check_id='max_length_1000',
    check=lambda prompt, answer: len(answer) <= 1000,
)
result = report.overall.metrics['check']
print(f'{result.baseline_score:.0%} -> {result.candidate_score:.0%}')
```

输出为 `20% -> 30%`。10 道题中，符合长度限制的回答从 2 条增加到 3 条。例如，两个模型都通过了 IFEval 的 5 号题，但只有新模型的回答能完整显示。

把 `check` 换成自己的规则即可。返回 `True` 表示通过，`False` 表示未通过，`None` 表示无法判断。比较时只统计两边都能判断的回答。只检查一份报告时，去掉 `baseline_dir`，查看 `result.candidate_score`。

```{dropdown} 如何分组、导入外部评分或查看单条回答？
在上面的 IFEval 对比命令后加 `--format json --detail samples`，可以看到每道题的 `case_ref` 和每条回答的 `record_ref`。用实际编号替换下例中的 `…`，JSONL 文件每行一条记录。

- **按场景分组**。添加 `--labels labels.jsonl --group-by scenario`。同一道题只需标一次，例如 `{"case_ref":"…","labels":{"scenario":"email"}}`。有效题目不足 20 道时会标为样本不足（`sparse`）。达到 20 道且通过率比总体低至少 10 个百分点时会标为弱项（`weak`）。
- **导入外部评分**。添加 `--check-id style --verdicts checks.jsonl`，例如 `{"record_ref":"…","check_id":"style","verdict":false}`。没有评分的回答按未知处理。
- **只看某条回答**。将 `--detail samples` 换成 `--detail evidence --select <record_ref>`。只展示所选回答的脱敏片段，汇总结果不变。
```

## 对比 Agent 技能更新前后

以 MS-Agent 的 SearchQA 为例，比较初始技能（`init`）和验证集选出的最佳技能（`best`）在同一批测试题上的表现。

把 `test.json` 和结果目录换成你的路径。确认三个版本使用了相同的运行环境和评分器，再填入对应的版本标识。导入结果会保存到新目录 `feedback`。

```bash
python examples/agent/searchqa_feedback.py test.json workdir/test/{init,last,best} \
  --output feedback --environment skills-only-v1 --verifier searchqa-a8c249d3
evalscope analyze --baseline-dir feedback/init --run-dir feedback/best --task-mode --format json
```

在 `task_success` 下查看 `fixed`（改对）和 `regressed`（退步）。例如，在一次 24 题的测试中，最佳版改对 4 题、退步 1 题，净增 3 题。要比较最终版和初始版，把 `feedback/best` 换成 `feedback/last`。

## 对比自己的评测结果

将 `--baseline-dir` 换成基准模型的运行目录，`--run-dir` 换成新模型的运行目录，例如 `outputs/20261116_120000`。每个目录应包含一次评测的配置和逐题评分。只有一个数据集时可以省略 `--benchmark`。

**先看比较了多少题。** `Common` 是两边都能判定成败的共同题目数，只有这些题参与通过率计算。`Excluded` 包括只出现在一边或成败未知的题。重复采样按相同采样序号逐次比较。只重评部分子集时，以本次报告列出的子集为准。如果排除的题很多，先用[评测诊断](diagnosis.md)检查缺失和评分异常。

普通模型对比支持单轮文本题，可以比较同一模型的不同版本。题目顺序可以不同，子集和题目内容需要一致。如果比较中断，请先核对参考答案、评测版本、生成和评分设置，以及本次评测用到的插件版本。

如果提示评分版本不同或无法核实，请在同一版本的 EvalScope 中分别用 `--use-cache <原运行目录> --rerun-review` 重新评分，再做比较。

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
