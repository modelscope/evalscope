# Compare evaluation runs

Which answers improved after a model change? Which ones got worse? [Open the sample reports](../get_started/visualization.md#compare-the-sample-reports), select `qwen-plus` and `qwen3-max` in **Evaluations**, and click **Compare**. No API key is needed to inspect saved results.

| Goal | Where to start |
| --- | --- |
| Compare dataset scores | [Score Comparison](#score-comparison) |
| Find new failures | [Answer Comparison → By outcome](#find-new-failures) |
| Inspect three models or set a threshold | [Answer Comparison → Filter by score](#filter-by-score) |
| Estimate performance for your workload | [Score Comparison → Weight scores by workload](#weight-subsets-by-your-workload) |

## Score Comparison

For benchmarks that use a model to grade answers, use the same `judge.models` for both runs. If each model graded its own answers, set a common judge and use `rerun_review=True` with each cached run to rescore the original predictions.

**Absolute** shows the original scores for all selected reports. For side-by-side answers, choose two or three reports in the left panel.

Choose **Vs Baseline** and set `qwen-plus` as the baseline. In the IFEval column, `qwen-plus` scores 90% and `qwen3-max` scores 80%. Click **-10 pp** to see the answers behind that ten-percentage-point drop.

![The IFEval column shows a difference of -10 pp for qwen3-max](https://sail-moe.oss-cn-hangzhou.aliyuncs.com/yunlin/images/evalscope/doc/webui/20261228-1bb2e998/compare-scores-en.webp)

## Find new failures

**Answer Comparison** opens on **Newly incorrect** when the candidate missed a question the baseline passed. Of the ten questions, both models passed eight and missed one. The remaining question asks for a letter entirely in lowercase. The candidate used capital letters in the signature `[Your Name]`.

![The baseline used lowercase throughout, while the candidate capitalized its signature](https://sail-moe.oss-cn-hangzhou.aliyuncs.com/yunlin/images/evalscope/doc/webui/20261228-1bb2e998/compare-outcomes-en.webp)

- Choose **Newly correct** to inspect fixes. If there are fixes and no new failures, they appear first.
- Expand **Reference and scoring details** to check the verdict. Click either sample number to open the original report. The numbers can differ.
- To investigate a group of failures, choose **Newly incorrect → View diagnosis** and [filter by issue](diagnosis.md).

**By outcome** requires two single-turn text evaluations with verifiable, compatible scoring settings. The pass rate covers only shared questions with a verdict in both runs. The score table shows the original metric, which may cover different samples.

<span id="prediction-comparison"></span>

## Filter by score

Choose a dataset and subset shared by two or three models. For IFEval, select `default`, keep the threshold at 0.99 and click **Split**. This finds questions where at least one model reaches the threshold and another falls below it. You can also filter each model separately.

![One of ten IFEval questions has scores on opposite sides of the threshold](https://sail-moe.oss-cn-hangzhou.aliyuncs.com/yunlin/images/evalscope/doc/webui/20261228-1bb2e998/compare-scores-filter-en.webp)

The threshold only filters the view. Each model’s rate excludes unscored answers. Select three models or open a pair without verifiable verdicts and the page automatically uses score filters. Ambiguous matches are skipped. Multi-turn conversations and agent traces retain their own context.

## Weight subsets by your workload

In **Score Comparison → Vs Baseline**, expand **Weight scores by workload** and select IQuiz. Enter 80% for IQ and 20% for EQ, then click **Apply weights**. The original pass rates are 85% and 80%. With this workload mix they become 94% and 92%. Click **Reset** to restore the original shares.

![The IQuiz gap falls from five percentage points to two after weighting](https://sail-moe.oss-cn-hangzhou.aliyuncs.com/yunlin/images/evalscope/doc/webui/20261228-1bb2e998/compare-mix-en.webp)

Each subset needs shared questions with known verdicts and a positive share. The shares must add up to 100%. The calculation leaves the original reports intact.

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

Both models have the same IQ pass rate. The candidate trails by ten percentage points on EQ, so reducing the share of EQ narrows the overall gap.

## Compare in the CLI and Python

Run this command from the repository root to compare the two bundled IFEval reports.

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

The candidate fixed no questions (`Fixed`) and missed one previously correct question (`Regressed`). The entry `default/8` identifies sample 8 in the new report’s `default` subset.

The command lists up to five examples of each change using indices from the new run. Use Python to see all changes and the corresponding indices in both reports.

```python
from evalscope.analysis import compare_runs

result = compare_runs(
    'examples/viz/qwen-plus',
    'examples/viz/qwen3-max',
    benchmark='ifeval',
)
print(result.fixed, result.regressed)
```

## Check saved answers against a new requirement

A notification can follow every formatting rule and still omit a parcel ID. Inspect a few answers that passed in both runs with `compare_outcomes`, then check all answers independently with `analyze_feedback`. Omit `baseline_dir` for a single run. Select models with `model` and `baseline_model` in multi-model directories.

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

The example runs illustrate evidence selection. The check applies only to prompts containing exactly one matching ID. With no applicable questions, `common` is zero and scores are `None`. A trusted Python callback receives raw local text, including explicit empty answers. Missing text stays unknown. Return only `True`, `False` or `None`. Exceptions propagate. Checks leave the original scores and reports intact.

### Feedback for agents

Use `--detail evidence --select <record_ref>` or `select=[record_ref]` to expand text for just the requested side.

The default `summary` contains aggregates and requested dimensions. `samples` adds positions, references, outcomes and exclusion reasons. `evidence` adds bounded, redacted text, scoring explanations and tool evidence. `select` filters paired details only. The host controls access. Use public codes for dimensions and check names. JSON feedback makes no model calls. Run [diagnostics](diagnosis.md) separately for model-assisted analysis.

External frameworks can return decisions. Export references first, then put the two example rows below in `labels.jsonl` and `checks.jsonl` respectively. Substitute actual references from each side of `samples.json`. The CLI accepts data files only.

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

- `case_ref` shares labels across generations of a question. `record_ref` identifies one answer within a run. Export references again after moving runs or changing answers. Order is irrelevant. Conflicts, unknown references and mismatched check IDs raise errors. Missing and null decisions remain unknown. Python accepts `labels=[CaseLabels(...)]` and either `verdicts=[Verdict(...)]` or a local `check`.
- Each metric has independent coverage. Read `common`, `excluded` and `exclusions` before interpreting `delta` (candidate minus baseline, multiply ratios by 100 for percentage points). `passed_but_failed_check` counts disagreements on each side. Audit the check itself on a sample.
- `group_by` combines named native metadata and imported labels. Use one scalar type per dimension. Missing values form a separate group. Declare anticipated combinations with `expected_groups=[{'scenario': 'parcel', 'constraints': 'multiple'}]`. Distinguish uncovered, unknown, sparse and weak groups. Weak groups need at least 20 distinct scored questions and a pass rate at least 10 percentage points below the overall rate by default. Groups use observed frequencies. `subset_weights` affects overall scores only. Missing coverage in any weighted subset leaves the estimate unavailable.
- Identify gaps before training. Freeze checks and label definitions, then measure gains and regressions on independent held-out questions. The caller owns synthesis, training and selection.

### Compare agent tasks

Set `task_mode=True` or `--task-mode` to pair by subset, stable task ID and generation. Save the following fields in `sample_metadata.feedback_task` without `record_ref`, or export sample references and supply `tasks=[TaskBinding(...)]` or `--tasks tasks.jsonl`.

```json
{"record_ref":"<record_ref>","case_id":"q17","context":"input-v3","environment":"index-v2-readonly","verifier":"em@1","scope":"root","version":"skill-v2"}
```

Identify full input context, initial environment and permissions with `context` and `environment`. Use `root` or a stable subtree name for `scope`. Set `version` to the workflow under comparison. Conflicting conditions fail validation. Unidentified tasks keep side-specific observations only. Step counts may differ. Task outcomes, tools, duration, token usage and safety have separate coverage. Missing signals remain unknown. Tool success alone cannot establish recorded task success.

See `examples/agent/searchqa_feedback.py` in the repository for MS-Agent SearchQA. It reports saved EM and F1 per version before comparing common tasks, tracking missing files and empty rollouts separately.

## Compare your own runs

Set `--baseline-dir` to the earlier run directory and `--run-dir` to the new one, such as `outputs/20261116_120000`. Each directory should contain the configuration and per-question scores from one evaluation. You can omit `--benchmark` if there is only one benchmark.

**Check how many questions count.** Pass rates use only questions with a known outcome in both runs (`Common`). `Excluded` counts questions missing from either run or missing a verdict. Repeated attempts match by generation number. If you rescore only some subsets, the comparison uses the subsets listed in the new report. If many questions are excluded, check for missing results and scoring errors in [Evaluation diagnostics](diagnosis.md).

You can compare different revisions of a model on single-turn text questions. Question order can differ, but the subset and question text must match. If the comparison stops, check the reference answers, evaluation versions, generation and scoring settings, and versions of the plugins used in the evaluation.

If EvalScope reports a different or unverifiable scoring version, rescore each run with the same EvalScope version using `--use-cache <run-dir> --rerun-review` before comparing them.

## Check gains across seeds

Replace the paths below with your run directories. For each seed, list the baseline first and the new model second.

```python
from evalscope.analysis import compare_replicates

result = compare_replicates({
    'seed1': ('outputs/base-1', 'outputs/new-1'),
    'seed2': ('outputs/base-2', 'outputs/new-2'),
}, benchmark='gsm8k')
print(result.wins, result.ties, result.losses)
print(f'{result.mean_delta * 100:+.2f} pp')
```

Every run uses the same questions with known outcomes. Each seed contributes equally to the mean difference. Even when the average is positive, check how often performance dropped. View individual results in `result.pairs`.

## Check how well a development set selects models

Replay a past decision using two run directories per candidate, development first and independent holdout second. Both runs must use the same model revision. Set `reference` to the model you would have used without running a selection experiment.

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

**Check the model versions first.** Each group in `shared_model_configs` lists candidates with identical saved model settings. For example, two LoRA adapters may share a base model name. Check your training records to confirm that each pair of runs used the same checkpoint before interpreting the scores.

`gain_over_reference` measures how much the development winner gained or lost on the holdout compared with your reference. `regret` measures the gap to the best holdout score among the candidates. If several models tie for first on development, the comparison averages their holdout scores.

Split the data before the experiment and reserve the holdout for validation. EvalScope checks for identical questions and shared source labels. It cannot detect every paraphrase.
