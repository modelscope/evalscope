# 对比两次评测

想知道换模型后哪些题答得更好、哪些题退步了？[打开示例报告](../get_started/visualization.md#快速体验)，在**评估**中勾选 `qwen-plus` 和 `qwen3-max`，点击**对比**。查看已有结果无需 API Key。

| 想做什么 | 从哪里开始 |
| --- | --- |
| 比较各数据集的得分 | [分数对比](#分数对比) |
| 找到新模型答错的题 | [回答对比 → 按答题结果](#找到新增错题) |
| 并排看三个模型，或自定义分数线 | [回答对比 → 按分数筛选](#按分数筛选) |
| 估算不同业务占比下的表现 | [分数对比 → 按业务占比计算得分](#按业务占比比较) |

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

## 从历史回答中补查业务要求

格式合格的通知也可能漏掉包裹编号。用 `compare_outcomes` 抽查两版都通过的回答，再用 `analyze_feedback` 对所有回答独立检查。省略 `baseline_dir` 可分析单次运行。多模型目录用 `model` 和 `baseline_model` 选择模型。

```python
from evalscope.analysis import analyze_feedback, compare_outcomes

base, new = 'examples/viz/qwen-plus', 'examples/viz/qwen3-max'
pairs = compare_outcomes(base, new, benchmark='ifeval')
review = analyze_feedback(new, baseline_dir=base, benchmark='ifeval',
                          detail='evidence', select=pairs.both_passed[:2])
print(review.overall.metrics['task_success'].common, len(review.samples))  # 10 2

def keep_id(prompt: str, answer: str) -> bool | None:
    import re
    ids = re.findall(r'\b[A-Z]{3}-[0-9]{4}\b', prompt)
    return ids[0] in answer if len(ids) == 1 else None

report = analyze_feedback(new, baseline_dir=base, benchmark='ifeval',
                          check_id='keep_id@1', check=keep_id)
print(report.overall.metrics['check'].common)
```

示例目录用于演示取证，只有题目含一个指定格式的编号才适用补查。没有适用题时，`common` 为 0，分数为 `None`。回调接收本地原文，空字符串可判，缺失文本记未知。只能返回 `True`、`False` 或 `None`。异常直接抛出。检查结果与原评分并列，不更改历史报告。

### 给 Agent 的反馈

按引用取证时使用 `--detail evidence --select <record_ref>` 或 `select=[record_ref]`。一侧的引用只展开该侧原文。

默认 `summary` 只返回汇总和指定分组。`samples` 增加位置、引用、判定及排除原因。`evidence` 增加经过脱敏和截断的文本、评分说明与工具记录。`select` 只限制配对明细，全部统计仍使用完整范围。宿主控制访问权限，分组值和检查名称应使用可公开的短代码。JSON 模式不会启动模型。需要模型归因时单独运行[评测诊断](diagnosis.md)。

外部框架也能回传判定。先从 `samples.json` 读取引用，将下方两种示意行分别写入 `labels.jsonl` 和 `checks.jsonl`。每个回答使用对应侧的真实引用。CLI 只接收数据文件。

```bash
evalscope analyze --run-dir candidate --baseline-dir base --benchmark ifeval \
  --format json --detail samples > samples.json

evalscope analyze --run-dir candidate --baseline-dir base --benchmark ifeval \
  --format json --labels labels.jsonl --group-by scenario constraints \
  --check-id keep_id@1 --verdicts checks.jsonl
```

```json
{"case_ref":"<case_ref>","labels":{"scenario":"parcel","constraints":"multiple"}}
```

```json
{"record_ref":"<record_ref>","check_id":"keep_id@1","verdict":false,"reason":"missing_id"}
```

- `case_ref` 对应同一道题，跨采样共享标签。`record_ref` 对应一次运行的一份回答。移动目录或修改回答后需重新导出。回传允许乱序，冲突、未知引用和检查版本不符会报错。漏传和 `null` 都记未知。Python 使用 `labels=[CaseLabels(...)]`、`verdicts=[Verdict(...)]`，后者与 `check` 二选一。
- 每项指标独立计算可判数和共同分母。查看 `common`、`excluded` 和 `exclusions` 后再解释 `delta`（新版减旧版，比例差乘 100 得百分点）。`passed_but_failed_check` 按单边统计原判通过但补查失败的题次。补查本身也需抽样复核。
- `group_by` 联合统计指定的原生元数据和外部标签。每维使用同一类型的单值，缺失单列。用 `expected_groups=[{'scenario': 'parcel', 'constraints': 'multiple'}]` 声明预期组合。区分未覆盖、不可判、样本不足和偏弱。默认至少 20 道不同的可判题、通过率低于总体至少 10 个百分点才提示偏弱。组内按实际题次计算，`subset_weights` 只影响总体。缺少可判子集时加权分不可估计。
- 训练前按场景找问题，训练后冻结规则和标签定义，用独立验收题复测收益和退步。数据合成、训练与选模由外部框架控制。

### 对比 Agent 任务

使用 `task_mode=True` 或 `--task-mode` 按子集、稳定任务 ID 和采样序号配对。由宿主在 `sample_metadata.feedback_task` 保存下列字段，或先导出逐题引用，再用 `tasks=[TaskBinding(...)]` 或 `--tasks tasks.jsonl` 回传。内嵌时去掉 `record_ref`。

```json
{"record_ref":"<record_ref>","case_id":"q17","context":"input-v3","environment":"index-v2-readonly","verifier":"em@1","scope":"root","version":"skill-v2"}
```

`context` 和 `environment` 应标识完整输入、环境初态及权限。`scope` 用 `root` 或稳定的子任务名。`version` 标识被比较的工作流。条件冲突会拒绝比较，缺少身份的记录只保留单边结果。工具调用次数可以变化。任务成败、工具、耗时、Token 和安全信号分别统计。无记录时保留未知。录制任务不能用工具成功率代替任务成功率。

仓库中的 `examples/agent/searchqa_feedback.py` 读取 MS-Agent SearchQA 逐题输出，先列出各版已保存的 EM 和 F1，再比较共同可判任务。缺文件与空轨迹单列。

## 对比自己的评测结果

将 `--baseline-dir` 换成基准模型的运行目录，`--run-dir` 换成新模型的运行目录，例如 `outputs/20261116_120000`。每个目录应包含一次评测的配置和逐题评分。只有一个数据集时可以省略 `--benchmark`。

**先看比较了多少题。** `Common` 是两边都能判定成败的共同题目数，只有这些题参与通过率计算。`Excluded` 包括只出现在一边或成败未知的题。重复采样按相同采样序号逐次比较。只重评部分子集时，以本次报告列出的子集为准。如果排除的题很多，先用[评测诊断](diagnosis.md)检查缺失和评分异常。

目前支持单轮文本题，可以比较同一模型的不同版本。题目顺序可以不同，子集和题目内容需要一致。如果比较中断，请先核对参考答案、评测版本、生成和评分设置，以及本次评测用到的插件版本。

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
