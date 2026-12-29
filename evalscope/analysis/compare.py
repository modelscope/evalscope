"""Compare task outcomes from existing EvalScope runs without rerunning inference."""

import hashlib
import json
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from math import fsum, isclose, isfinite
from pathlib import Path
from statistics import mean

from pydantic import BaseModel, ConfigDict, Field

from evalscope.api.agent.trace import EventType
from evalscope.api.analysis import SampleDiagnosis
from evalscope.api.analysis.config import TraceAnalysisConfig
from evalscope.evaluation_versioning import ComparisonIdentity
from evalscope.report.diagnosis import iter_review_files

from .inputs import SampleInput, load_inputs

_Path = str | Path
_Weights = Mapping[str, float] | None
_Key = tuple[str, str, int]  # subset, question digest, generation index


class SampleMatch(BaseModel):
    """Locations of the same question in the two original review files."""

    subset: str
    baseline_index: int
    candidate_index: int


class ScoreChange(BaseModel):
    """Pass rates and signed change on the same observations, in fractions."""

    common: int
    excluded: int
    baseline_score: float
    candidate_score: float
    delta: float


class RunComparison(ScoreChange):
    """Per-question transitions and per-subset results for a pair of runs."""

    benchmark: str
    baseline_model: str
    candidate_model: str
    fixed: list[SampleMatch]
    regressed: list[SampleMatch]
    subsets: dict[str, ScoreChange | None]

    def regression_samples(self, samples: Iterable[SampleDiagnosis]) -> dict[str, list[int]]:
        """Group positions in regressed by observed issue using the candidate's original sample keys."""
        positions = {(m.subset, m.candidate_index): i for i, m in enumerate(self.regressed)}
        issues: dict[str, list[int]] = {}
        for sample in samples:
            position = positions.get((sample.key.subset, sample.key.index))
            if position is not None:
                for issue in dict.fromkeys(sample.issue_types):
                    issues.setdefault(issue, []).append(position)
        return issues


class ReplicateComparison(BaseModel):
    """Each named pair contributes once, regardless of its number of reviews."""

    pairs: dict[str, ScoreChange]
    mean_delta: float
    wins: int
    ties: int
    losses: int


class SplitScores(BaseModel):
    """Candidate pass rates on the common, scored questions in a split."""

    common: int
    excluded: int
    scores: dict[str, float]
    winners: list[str]


class SelectionReport(BaseModel):
    """Retrospective holdout performance under uniform tie breaking on development scores."""

    development: SplitScores
    holdout: SplitScores
    selected_score: float
    reference: str
    gain_over_reference: float
    regret: float
    shared_model_configs: list[list[str]]
    """Groups of candidates with the same recorded model settings. Verify their checkpoint assignments externally."""


class AgentTask(BaseModel):
    """Trusted task identity embedded by the importer in sample_metadata.feedback_task."""

    model_config = ConfigDict(extra='forbid', str_strip_whitespace=True, str_min_length=1, hide_input_in_errors=True)
    case_id: str
    context: str
    environment: str
    verifier: str
    scope: str
    version: str


class _Outcome(BaseModel):
    index: int
    expected: str
    passed: bool | None
    sample: SampleInput | None = Field(default=None, exclude=True)


class _Run(BaseModel):
    identity: ComparisonIdentity
    model: str
    rows: dict[_Key, _Outcome]
    sources: set[str]


def _digest(value: object) -> str:
    return hashlib.sha256(json.dumps(value, ensure_ascii=False).encode()).hexdigest()


def _task_prompt(sample: SampleInput) -> str:
    # Only skip trace-linked reminders. Preserve initial instructions and real follow-up questions.
    trace = sample.record.agent_trace
    reminders = set()
    generated = False
    for event in trace.events if trace else ():
        if event.type == EventType.MODEL_GENERATE:
            generated = True
        elif event.type == EventType.NUDGE or (
            generated and event.type == EventType.ENV_EXEC and event.payload.get('source') == 'system'
        ):
            reminders.add(event.message_id)
    return '\n'.join(
        m.text for m in sample.record.messages if m.role == 'user' and not m.tool_call_id and m.id not in reminders
    )


def _identity(sample: SampleInput, repeats: int, task: AgentTask | None = None) -> tuple[_Key, str]:
    record = sample.record
    messages = record.messages
    repeat = record.sample_score.generation_index
    if (repeat is None and repeats > 1) or not 0 <= (repeat or 0) < repeats:
        raise ValueError('Expected a valid generation index for repeated questions')
    if task:
        # Tool calls and generated answers can change. The task and evaluation conditions cannot.
        system = [m.text for m in messages if m.role == 'system']
        prompt = _task_prompt(sample)
        environment = record.agent_trace.environment if record.agent_trace else None
        expected = _digest(
            [task.context, task.environment, task.verifier, task.scope, record.target, system, prompt, environment]
        )
        return (sample.key.subset, _digest(task.case_id), repeat or 0), expected
    if messages and messages[-1].role == 'assistant':
        messages = messages[:-1]
    if (
        record.agent_trace
        or [m.role for m in messages] not in (['user'], ['system', 'user'])
        or any(isinstance(m.content, list) and any(p.type != 'text' for p in m.content) for m in messages)
        or not messages[-1].text.strip()
    ):
        raise ValueError('Comparison requires single-turn text questions with an unambiguous input')
    # Indices can change after shuffling. Never use the answer, a generated message or its ID as the join key.
    question = _digest(messages[-1].text)
    expected = _digest([messages[0].text if len(messages) == 2 else None, record.target])
    return (sample.key.subset, question, repeat or 0), expected


def _load(
    path: _Path, benchmark: str | None, model: str | None = None, *, task_mode: bool = False, keep_samples: bool = False
) -> _Run:
    root = Path(path)
    choices = {
        (f.model, f.benchmark)
        for f in iter_review_files(str(root))
        if (benchmark is None or f.benchmark == benchmark) and (model is None or f.model == model)
    }
    if len(choices) != 1:
        raise ValueError(f'Expected one model and benchmark in {root}. Check the run directory and benchmark name.')
    model, name = choices.pop()
    config = root / 'configs' / 'task_config.yaml'
    identity = ComparisonIdentity.from_snapshot(config, name)
    inputs = load_inputs(str(root), model, name, TraceAnalysisConfig())
    execution = inputs.report.execution_summary if inputs.report else None
    if inputs.unreadable or not inputs.samples or (execution and execution.requested != len(inputs.samples)):
        raise ValueError(f'Incomplete or unreadable reviews in {root}. Finish the evaluation before comparing.')
    if execution and execution.subsets:
        counts = Counter(s.key.subset for s in inputs.samples)
        if any(counts[name] != part.requested for name, part in execution.subsets.items()):
            raise ValueError(f'Review counts by subset differ from the report in {root}')
    rows = {}
    sources = set()
    judges = set()
    versions = set()
    for sample in inputs.samples:
        summary = sample.record.sample_score.score.judge_summary
        if summary:
            judges.update(summary.judge_models)
        meta = sample.record.sample_score.sample_metadata or {}
        if task_mode and 'feedback_task' not in meta:
            raise ValueError(f'Missing feedback_task for {sample.key}')
        task = AgentTask.model_validate(meta['feedback_task']) if task_mode else None
        if task:
            versions.add(task.version)
        key, expected = _identity(sample, inputs.repeats, task)
        if key in rows:
            raise ValueError(f'Ambiguous duplicate question in {root} at {sample.key}')
        rows[key] = _Outcome(
            index=sample.key.index,
            expected=expected,
            passed=sample.case.outcome.task_success,
            sample=sample if keep_samples else None,
        )
        sources.add(key[1])
        lineage = meta.get('lineage_id')
        if lineage is not None and lineage != '':
            sources.add(_digest(['lineage', lineage]))
    if len(versions) > 1:
        raise ValueError('Expected a single workflow version per run')
    # An implicit judge is absent from the task snapshot. Keep the observed judges when comparing models.
    if judges:
        identity.settings['judge_models'] = _digest(sorted(judges))
    return _Run(identity=identity, model=model, rows=rows, sources=sources)


class _Matched(BaseModel):
    """Use a single denominator for all candidates, including across paired seeds."""

    common: list[_Key]
    totals: dict[str, int]
    weights: dict[str, float]

    @property
    def excluded(self) -> int:
        return sum(self.totals.values()) - len(self.common)

    def score(self, run: _Run) -> float:
        """Use empirical frequencies unless the caller specified a target mix."""
        counts = Counter(k[0] for k in self.common if run.rows[k].passed)
        if not self.weights:
            return sum(counts.values()) / len(self.common)
        sizes = Counter(k[0] for k in self.common)
        return fsum(weight * (counts[s] / sizes[s]) for s, weight in self.weights.items()) / fsum(self.weights.values())

    def change(self, baseline: _Run, candidate: _Run) -> ScoreChange:
        """Compute a difference using identical coverage and weights on both sides."""
        a, b = self.score(baseline), self.score(candidate)
        return ScoreChange(
            common=len(self.common), excluded=self.excluded, baseline_score=a, candidate_score=b, delta=b - a
        )

    def rank(self, runs: Mapping[str, _Run]) -> SplitScores:
        """Preserve all tied winners instead of using directory order as a tiebreaker."""
        scores = {name: self.score(run) for name, run in runs.items()}
        best = max(scores.values())
        return SplitScores(
            common=len(self.common),
            excluded=self.excluded,
            scores=scores,
            winners=sorted(name for name, value in scores.items() if isclose(value, best, rel_tol=0, abs_tol=1e-12)),
        )


def _aligned_keys(runs: list[_Run]) -> dict[_Key, str]:
    expected = {}
    for run in runs:
        runs[0].identity.check_compatible(run.identity)
        for key, row in run.rows.items():
            if expected.setdefault(key, row.expected) != row.expected:
                raise ValueError(
                    f'System prompt, task conditions or reference answer changed in subset {key[0]} at index {row.index}'
                )
    return expected


def _match(runs: list[_Run], weights: _Weights) -> _Matched:
    expected = _aligned_keys(runs)
    common = [k for k in expected if all(k in r.rows and r.rows[k].passed is not None for r in runs)]
    if not common:
        raise ValueError('No common questions with known task outcomes. Check the inputs and scoring results.')
    totals = Counter(k[0] for k in expected)
    if weights is not None:
        if set(weights) != set(totals) or any(not isfinite(w) or w <= 0 for w in weights.values()):
            raise ValueError('Provide a positive finite weight for every subset')
        if set(weights) != {key[0] for key in common}:
            raise ValueError('A weighted subset has no common scored questions')
    return _Matched(common=common, totals=totals, weights=weights or {})


def compare_runs(
    baseline: _Path, candidate: _Path, *, benchmark: str | None = None, subset_weights: _Weights = None
) -> RunComparison:
    """Compare two saved runs on the same questions. Optional subset weights change rates, never the sample lists."""
    return compare_outcomes(
        baseline, candidate, benchmark=benchmark, subset_weights=subset_weights, include_unchanged=False
    ).comparison


class ComparisonDetails(BaseModel):
    """Additional locations for interactive browsing, with the observed mix for reference."""

    comparison: RunComparison
    observed: ScoreChange
    both_passed: list[SampleMatch]
    both_failed: list[SampleMatch]


def compare_outcomes(
    baseline: _Path,
    candidate: _Path,
    *,
    benchmark: str | None = None,
    subset_weights: _Weights = None,
    baseline_model: str | None = None,
    candidate_model: str | None = None,
    include_unchanged: bool = True,
) -> ComparisonDetails:
    """Collect transitions once, using the original sample locations for each model."""
    a = _load(baseline, benchmark, baseline_model)
    b = _load(candidate, benchmark, candidate_model)
    matched = _match([a, b], subset_weights)
    fixed, regressed, both_passed, both_failed = [], [], [], []
    groups = {s: [] for s in sorted(matched.totals)}
    for k in sorted(matched.common, key=lambda k: (k[0], b.rows[k].index)):
        groups[k[0]].append(k)
        left, right = a.rows[k], b.rows[k]
        if left.passed == right.passed:
            if not include_unchanged:
                continue
            bucket = both_passed if right.passed else both_failed
        else:
            bucket = fixed if right.passed else regressed
        bucket.append(SampleMatch(subset=k[0], baseline_index=left.index, candidate_index=right.index))
    change = matched.change(a, b)
    comparison = RunComparison(
        **change.model_dump(),
        benchmark=a.identity.benchmark,
        baseline_model=a.model,
        candidate_model=b.model,
        fixed=fixed,
        regressed=regressed,
        subsets={
            s: _Matched(common=keys, totals={s: matched.totals[s]}, weights={}).change(a, b) if keys else None
            for s, keys in groups.items()
        },
    )
    return ComparisonDetails(
        comparison=comparison,
        observed=matched.model_copy(update={'weights': {}}).change(a, b) if matched.weights else change,
        both_passed=both_passed,
        both_failed=both_failed,
    )


def compare_replicates(
    pairs: Mapping[str, tuple[_Path, _Path]], *, benchmark: str | None = None, subset_weights: _Weights = None
) -> ReplicateComparison:
    """Compare named (baseline, candidate) pairs on questions scored in every run."""
    if not pairs:
        raise ValueError('Provide at least one named pair of runs')
    if len({(Path(a).resolve(), Path(b).resolve()) for a, b in pairs.values()}) != len(pairs):
        raise ValueError('Duplicate pair of run directories')
    runs = {seed: (_load(a, benchmark), _load(b, benchmark)) for seed, (a, b) in pairs.items()}
    matched = _match([run for pair in runs.values() for run in pair], subset_weights)
    changes = {seed: matched.change(*pair) for seed, pair in runs.items()}
    deltas = [c.delta for c in changes.values()]
    return ReplicateComparison(
        pairs=changes,
        mean_delta=mean(deltas),
        wins=sum(d > 0 for d in deltas),
        ties=deltas.count(0),
        losses=sum(d < 0 for d in deltas),
    )


def validate_model_selection(
    candidates: Mapping[str, tuple[_Path, _Path]],
    *,
    reference: str,
    benchmark: str | None = None,
    subset_weights: _Weights = None,
) -> SelectionReport:
    """Check development-set selection on independent holdout runs for the same candidates, with a fixed reference."""
    if len(candidates) < 2 or reference not in candidates:
        raise ValueError('Provide at least two candidates including the reference')
    dev, holdout = {}, {}
    by_model: dict[tuple[str, str], list[str]] = defaultdict(list)
    for name, (left, right) in candidates.items():
        a, b = _load(left, benchmark), _load(right, benchmark)
        a.identity.check_compatible(b.identity)
        if a.model != b.model or a.identity.checkpoint != b.identity.checkpoint:
            raise ValueError(f'Model differs between splits for {name}')
        by_model[a.model, a.identity.checkpoint].append(name)
        dev[name], holdout[name] = a, b
    if set.union(*(r.sources for r in dev.values())) & set.union(*(r.sources for r in holdout.values())):
        raise ValueError('Development and holdout runs share a question or lineage')
    development = _match(list(dev.values()), subset_weights).rank(dev)
    target = _match(list(holdout.values()), subset_weights).rank(holdout)
    selected = mean(target.scores[n] for n in development.winners)
    return SelectionReport(
        development=development,
        holdout=target,
        selected_score=selected,
        reference=reference,
        gain_over_reference=selected - target.scores[reference],
        regret=max(target.scores.values()) - selected,
        shared_model_configs=sorted(sorted(names) for names in by_model.values() if len(names) > 1),
    )
