# Compare evaluation runs

Which questions did the new model get right this time? Which ones did it start getting wrong? Compare two saved runs with `evalscope analyze` to see both changes, even when the overall score stays flat. The comparison makes no model calls.

## Find regressions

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

Of these 10 questions, none went from incorrect to correct (`Fixed`) and one went from correct to incorrect (`Regressed`). Open [Prediction Comparison](../get_started/visualization.md#compare-the-sample-reports) and check sample 8 in the `default` subset. The question requires all lowercase letters, but `qwen3-max` signed the letter with `[Your Name]`.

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

## Compare your own runs

Set `--baseline-dir` to the earlier run directory and `--run-dir` to the new one, such as `outputs/20261116_120000`. Each directory should contain the configuration and per-question scores from one evaluation. You can omit `--benchmark` if there is only one benchmark.

**Check how many questions count.** Pass rates use only questions with a known outcome in both runs (`Common`). `Excluded` counts questions missing from either run or missing a verdict. Repeated attempts match by generation number. If you rescore only some subsets, the comparison uses the subsets listed in the new report. If many questions are excluded, check for missing results and scoring errors in [Evaluation diagnostics](diagnosis.md).

You can compare different revisions of a model on single-turn text questions. Question order can differ, but the subset and question text must match. If the comparison stops, check the reference answers, evaluation versions, generation and scoring settings, and versions of the plugins used in the evaluation.

If EvalScope reports a different or unverifiable scoring version, rescore each run with the same EvalScope version using `--use-cache <run-dir> --rerun-review` before comparing them.

## Weight subsets by your workload

Suppose IQ questions account for 80% of your workload and EQ questions for 20%. Apply that mix to the sample IQuiz results.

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

Both models have the same IQ pass rate. The new model scores 10 percentage points lower on EQ. The sample contains equal numbers of IQ and EQ questions, so the overall drop is 5 points by question count and 2 points with the workload weights. Every subset needs a positive weight and comparable questions. Weighting changes the overall rates and leaves the individual results intact.

## Check gains across seeds

Replace the paths below with your run directories. For each seed, list the baseline first and the new model second. Keep the same model and checkpoint on each side across seeds. A swapped pair or a change in revision raises an error.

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
