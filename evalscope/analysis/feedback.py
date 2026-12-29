"""Read-only feedback on saved answers. Model calls and update decisions belong to the caller."""

import math
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from statistics import fmean
from typing import Annotated, Literal

from pydantic import AfterValidator, BaseModel, ConfigDict, StrictBool, StringConstraints, validate_call

from evalscope.api.agent.trace import EventType
from evalscope.api.analysis import SampleRef
from evalscope.api.analysis.schema import AnalysisFactsConfig

from .compare import _aligned_keys, _digest, _load, _Path, _task_prompt
from .inputs import SampleInput
from .trace.export import _env_secrets, redact
from .trace.reader import build_view, has_nontext_output


def _public_code(value: str) -> str:
    if redact(value, []) != value:
        raise ValueError('Use a public code without credentials')
    return value


Code = Annotated[str, StringConstraints(pattern=r'^[\w.@+-]{1,96}$'), AfterValidator(_public_code)]
Scalar = Code | int | float | bool
Check = Callable[[str, str], bool | None]


class CaseLabels(BaseModel):
    """Caller-approved grouping dimensions, shared by every generation of a question."""

    model_config = ConfigDict(extra='forbid', strict=True, allow_inf_nan=False, hide_input_in_errors=True)
    case_ref: str
    labels: dict[Code, Scalar]


class Verdict(BaseModel):
    """One external decision for one saved answer and versioned check."""

    model_config = ConfigDict(extra='forbid', hide_input_in_errors=True)
    record_ref: str
    check_id: Code
    verdict: StrictBool | None


class Evidence(BaseModel):
    """Redacted excerpts and tool names, without tool arguments or results."""

    prompt: str
    answer: str | None
    tools: list[str]
    truncated: bool


class Observation(BaseModel):
    """One answer with independently observed metrics."""

    record_ref: str
    index: int
    values: dict[str, bool | float | None]
    unknown: dict[str, str]
    evidence: Evidence | None = None


class FeedbackSample(BaseModel):
    """All judgments for one question and generation, including unmatched records."""

    case_ref: str
    subset: str
    generation: int
    labels: dict[str, Scalar]
    baseline: Observation | None
    candidate: Observation | None
    transitions: dict[str, str]


class MetricFeedback(BaseModel):
    """Scores use only common observations. Side counts include every known measurement."""

    baseline_known: int | None
    candidate_known: int
    common: int
    distinct: int
    excluded: int
    exclusions: dict[str, int]
    baseline_score: float | None
    candidate_score: float | None
    delta: float | None
    transitions: dict[str, int]
    status: str


class FeedbackGroup(BaseModel):
    """Scores for one observed combination of dimensions."""

    labels: dict[str, Scalar | None]
    total: int
    distinct: int
    metrics: dict[str, MetricFeedback]
    passed_but_failed_check: dict[str, int]


class FeedbackReport(BaseModel):
    """Aggregate-only by default. Samples and evidence require explicit selection of detail."""

    paired: bool
    check_id: str | None
    overall: FeedbackGroup
    groups: list[FeedbackGroup]
    samples: list[FeedbackSample] | None = None


def _transition(left: bool, right: bool) -> str:
    if left == right:
        return 'both_passed' if right else 'both_failed'
    return 'fixed' if right else 'regressed'


def _answer(sample: SampleInput) -> str | None:
    record = sample.record
    if has_nontext_output(record):
        return None
    prediction = record.sample_score.score.prediction
    if isinstance(prediction, str):
        return prediction
    if record.messages:
        last = record.messages[-1]
        if last.role == 'assistant' and not last.tool_calls:
            if isinstance(last.content, str) or any(part.type == 'text' for part in last.content):
                return last.text
    return None


def _evidence(prompt: str, answer: str | None, tools: list[str], secrets: list[str]) -> Evidence:
    def clip(text: str) -> str:
        clean = redact(text, secrets)
        # Retrieval prompts often end with the actual question.
        return clean if len(clean) <= 1500 else clean[:749] + '…' + clean[-750:]

    return Evidence(
        prompt=clip(prompt),
        answer=clip(answer) if answer is not None else None,
        tools=[redact(name, secrets)[:96] for name in tools[:10]],
        truncated=len(prompt) > 1500 or len(answer or '') > 1500 or len(tools) > 10 or any(len(t) > 96 for t in tools),
    )


def _observe(
    sample: SampleInput,
    source: str,
    task_mode: bool,
    check: Check | None,
    verdicts: dict[str, Verdict] | None,
    evidence: bool,
    selected: set[str] | None,
    secrets: list[str],
) -> Observation:
    record, score = sample.record, sample.record.sample_score.score
    # Ignore message IDs generated on load. Changed answers must invalidate old verdicts.
    content = record.model_dump(mode='json', exclude_unset=True, exclude={'messages': {'__all__': {'id'}}})
    ref = _digest([source, sample.key.subset, sample.key.index, content])
    values: dict[str, bool | float | None] = {'task_success': sample.case.outcome.task_success}
    if task_mode:
        meta = score.metadata or {}
        f1 = sample.case.score_value.get('f1')
        values['f1'] = f1 if score.status.is_usable and f1 is not None and math.isfinite(f1) else None
        for name in ('historical_tokens', 'tool_calls'):
            value = meta.get(name)
            values[name] = value if type(value) in (int, float) and math.isfinite(value) and value >= 0 else None
        trace = record.agent_trace
        if trace:
            # A recorded model turn can have zero calls. An empty trace cannot establish that.
            if 'tool_calls' not in meta and (
                sample.case.tool_call_count or any(e.type == EventType.MODEL_GENERATE for e in trace.events)
            ):
                values['tool_calls'] = sample.case.tool_call_count
            if 'historical_tokens' not in meta and trace.total_usage:
                values['historical_tokens'] = trace.total_usage.total_tokens or None
    unknown = {k: 'unobserved' for k, v in values.items() if v is None}
    if not score.status.is_usable:
        unknown['task_success'] = score.status.value
    obs = Observation(record_ref=ref, index=sample.key.index, values=values, unknown=unknown)
    show = evidence and (selected is None or ref in selected)
    if check is not None or show:
        view = build_view(record, SampleRef(run_dir='', model='', benchmark='', **sample.key.model_dump()))
        prompt = _task_prompt(sample) if task_mode else view.user_text
        answer = _answer(sample)
        if show:
            obs.evidence = _evidence(prompt, answer, [t.name for t in view.tool_calls], secrets)
    if verdicts is not None:
        item = verdicts.get(ref)
        result = item.verdict if item else None
        missing = 'undecided' if item else 'not_submitted'
    elif check is not None:
        available = answer is not None and bool(prompt.strip())
        result = check(prompt, answer) if available else None
        if result is not None and type(result) is not bool:
            raise TypeError('A check must return bool or None')
        missing = 'undecided' if available else 'missing_text'
    else:
        return obs
    obs.values['check'] = result
    if result is None:
        obs.unknown['check'] = missing
    return obs


def _metric(rows: list[FeedbackSample], name: str, paired: bool) -> MetricFeedback:
    left, right, cases = [], [], set()
    missing, transitions, known = Counter(), Counter(), Counter()
    for row in rows:
        reasons = []
        for side in ('baseline', 'candidate') if paired else ('candidate',):
            obs = getattr(row, side)
            if obs is None:
                reasons.append(f'{side}:missing_record')
            elif obs.values[name] is None:
                reasons.append(f'{side}:{obs.unknown[name]}')
            else:
                known[side] += 1
        if reasons:
            missing[','.join(reasons)] += 1
            continue
        cases.add(row.case_ref)
        right.append(row.candidate.values[name])
        if paired:
            left.append(row.baseline.values[name])
            if name in row.transitions:
                transitions[row.transitions[name]] += 1
    a, b = fmean(left) if left else None, fmean(right) if right else None
    return MetricFeedback(
        baseline_known=known['baseline'] if paired else None,
        candidate_known=known['candidate'],
        common=len(right),
        distinct=len(cases),
        excluded=len(rows) - len(right),
        exclusions=dict(missing),
        baseline_score=a,
        candidate_score=b,
        delta=b - a if left else None,
        transitions=dict(transitions),
        status='observed' if right else 'unknown',
    )


def _summarize(rows: list[FeedbackSample], paired: bool, labels: dict) -> FeedbackGroup:
    names = (rows[0].candidate or rows[0].baseline).values
    disagreements = {}
    if 'check' in names:
        for side in ('baseline', 'candidate') if paired else ('candidate',):
            disagreements[side] = sum(
                obs.values['task_success'] is True and obs.values['check'] is False
                for row in rows
                if (obs := getattr(row, side))
            )
    return FeedbackGroup(
        labels=labels,
        total=len(rows),
        distinct=len({r.case_ref for r in rows}),
        metrics={name: _metric(rows, name, paired) for name in names},
        passed_but_failed_check=disagreements,
    )


@validate_call(config=ConfigDict(hide_input_in_errors=True))
def analyze_feedback(
    run_dir: _Path,
    *,
    baseline_dir: _Path | None = None,
    benchmark: str | None = None,
    model: str | None = None,
    baseline_model: str | None = None,
    task_mode: bool = False,
    detail: Literal['summary', 'samples', 'evidence'] = 'summary',
    select: Iterable[str] | None = None,
    check: Check | None = None,
    verdicts: Iterable[Verdict] | None = None,
    check_id: Code | None = None,
    labels: Iterable[CaseLabels] = (),
    group_by: Sequence[Code] = (),
) -> FeedbackReport:
    """Compare saved answers or agent tasks without inference or writes.

    A trusted local check receives the original user text and answer. External verdicts use record_ref.
    Labels use case_ref across generations. Selecting record references never changes the denominators.
    """
    paired = baseline_dir is not None
    if select is not None and detail == 'summary':
        raise ValueError('Select records only with samples or evidence detail')
    if baseline_model and not paired:
        raise ValueError('baseline_model requires baseline_dir')
    checks = sum(x is not None for x in (check, verdicts))
    if checks != (1 if check_id else 0):
        raise ValueError('Supply check_id and exactly one of check or verdicts together')
    if len(set(group_by)) != len(group_by):
        raise ValueError('Duplicate dimension')
    selected = set(select) if select is not None else None
    decisions = {} if verdicts is not None else None
    for item in verdicts or ():
        if item.check_id != check_id:
            raise ValueError('Wrong check_id')
        if decisions.setdefault(item.record_ref, item) != item:
            raise ValueError('Conflicting verdicts for record_ref')
    runs = {}
    if paired:
        runs['baseline'] = _load(baseline_dir, benchmark, baseline_model, task_mode=task_mode, keep_samples=True)
    runs['candidate'] = _load(run_dir, benchmark, model, task_mode=task_mode, keep_samples=True)
    benchmark = runs['candidate'].identity.benchmark
    refs = {
        key: _digest([benchmark, *key[:2], expected]) for key, expected in _aligned_keys(list(runs.values())).items()
    }
    tags = {ref: {} for ref in refs.values()}
    types = {}

    def merge(item: CaseLabels) -> None:
        if item.case_ref not in tags:
            raise ValueError('Unknown case_ref for labels')
        for name, value in item.labels.items():
            if name in group_by and (
                types.setdefault(name, type(value)) is not type(value)
                or tags[item.case_ref].setdefault(name, value) != value
            ):
                raise ValueError(f'Conflicting labels for dimension {name}')

    for item in labels:
        merge(item)
    secrets = _env_secrets() if detail == 'evidence' else []
    observed = {}
    for side, run in runs.items():
        path = baseline_dir if side == 'baseline' else run_dir
        source = _digest(
            [
                str(Path(path).resolve()),
                run.model,
                run.identity.benchmark,
                run.identity.checkpoint,
                sorted(run.identity.settings.items()),
            ]
        )
        for key, row in run.rows.items():
            if group_by:
                meta = row.sample.record.sample_score.sample_metadata or {}
                merge(CaseLabels(case_ref=refs[key], labels={d: meta[d] for d in group_by if meta.get(d) is not None}))
            obs = _observe(row.sample, source, task_mode, check, decisions, detail == 'evidence', selected, secrets)
            observed.setdefault(key, {})[side] = obs
    known = {obs.record_ref for pair in observed.values() for obs in pair.values()}
    if set(decisions or {}) - known or (selected or set()) - known:
        raise ValueError('Stale or unknown record_ref')
    rows, groups = [], defaultdict(list)
    samples = None if detail == 'summary' else []
    for key, ref in refs.items():
        pair = observed[key]
        row = FeedbackSample(
            case_ref=ref,
            subset=key[0],
            generation=key[2],
            labels=tags[ref],
            baseline=pair.get('baseline'),
            candidate=pair.get('candidate'),
            transitions={
                name: _transition(pair['baseline'].values[name], pair['candidate'].values[name])
                for name in ('task_success', 'check')
                if len(pair) == 2 and all(o.values.get(name) is not None for o in pair.values())
            },
        )
        rows.append(row)
        if samples is not None and (selected is None or any(o.record_ref in selected for o in pair.values())):
            samples.append(row)
        if group_by:
            groups[tuple(row.labels.get(d) for d in group_by)].append(row)
    overall = _summarize(rows, paired, {})
    config = AnalysisFactsConfig()
    grouped = []
    for values, members in groups.items():
        group = _summarize(members, paired, dict(zip(group_by, values)))
        for name in ('task_success', 'check'):
            metric = group.metrics.get(name)
            if metric and metric.common:
                gap = overall.metrics[name].candidate_score - metric.candidate_score
                if metric.distinct < config.weak_subset_min_samples:
                    metric.status = 'sparse'
                elif gap >= config.weak_subset_gap or math.isclose(gap, config.weak_subset_gap):
                    metric.status = 'weak'
        grouped.append(group)
    return FeedbackReport(paired=paired, check_id=check_id, overall=overall, groups=grouped, samples=samples)
