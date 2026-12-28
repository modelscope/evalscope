"""Deterministic feedback over complete saved review sets, independent of diagnostic sampling."""

import math
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from typing import Literal

from pydantic import BaseModel, TypeAdapter

from evalscope.api.analysis.schema import AnalysisFactsConfig

from .compare import SampleMatch, _aligned_keys, _coverage, _digest, _Key, _Path, _Weights
from .feedback_records import (
    AgentTask,
    CaseLabels,
    Check,
    Code,
    Observation,
    Scalar,
    TaskBinding,
    Verdict,
    _evidence,
    _prepare,
    _supplement,
)
from .trace.export import _env_secrets

_BINARY = {'task_success', 'check', 'safety_violation'}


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
    """One observed or explicitly requested combination of dimensions."""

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


def _metric(
    rows: dict[_Key, FeedbackSample],
    name: str,
    paired: bool,
    weights: _Weights,
) -> MetricFeedback:
    sides = ['baseline', 'candidate'] if paired else ['candidate']
    values = {side: {} for side in sides}
    missing = Counter()
    transitions = Counter()
    common = []
    for key, row in rows.items():
        reasons = []
        for side in sides:
            obs = getattr(row, side)
            if obs is None:
                reasons.append(f'{side}:missing_record')
            elif obs.values[name] is None:
                reasons.append(f'{side}:{obs.unknown[name]}')
            else:
                values[side][key] = obs.values[name]
            if paired and obs and obs.pairing_error:
                reasons.append(f'{side}:{obs.pairing_error}')
        if reasons:
            missing[','.join(reasons)] += 1
            continue
        common.append(key)
        if paired and name in _BINARY:
            a, b = values['baseline'][key], values['candidate'][key]
            if name == 'safety_violation':
                a, b = not a, not b
            row.transitions[name] = _transition(a, b)
            transitions[row.transitions[name]] += 1
    matched = _coverage(list(rows), common, weights)
    status = 'observed' if common else 'unknown' if rows else 'uncovered'
    if weights is not None and set(weights) != {k[0] for k in common}:
        status = 'missing_weighted_subset'
    scores = {side: matched.average(v) for side, v in values.items()} if status == 'observed' else {}
    left, right = scores.get('baseline'), scores.get('candidate')
    return MetricFeedback(
        baseline_known=len(values['baseline']) if paired else None,
        candidate_known=len(values['candidate']),
        common=len(common),
        distinct=len({rows[k].case_ref for k in common}),
        excluded=matched.excluded,
        exclusions=dict(missing),
        baseline_score=left,
        candidate_score=right,
        delta=right - left if paired and scores else None,
        transitions=dict(transitions),
        status=status,
    )


def _summarize(
    rows: dict[_Key, FeedbackSample],
    names: list[str],
    paired: bool,
    labels: dict[str, Scalar | None],
    weights: _Weights = None,
) -> FeedbackGroup:
    disagreements = {}
    if 'check' in names:
        for side in ['baseline', 'candidate'] if paired else ['candidate']:
            disagreements[side] = sum(
                obs.values['task_success'] is True and obs.values['check'] is False
                for row in rows.values()
                if (obs := getattr(row, side))
            )
    return FeedbackGroup(
        labels=labels,
        total=len(rows),
        distinct=len({r.case_ref for r in rows.values()}),
        metrics={name: _metric(rows, name, paired, weights) for name in names},
        passed_but_failed_check=disagreements,
    )


def _groups(
    rows: dict[_Key, FeedbackSample],
    dimensions: Sequence[str],
    expected: Iterable[Mapping[str, Scalar]],
    paired: bool,
    overall: FeedbackGroup,
    config: AnalysisFactsConfig,
) -> list[FeedbackGroup]:
    grouped = defaultdict(dict)
    types = {}

    def combination_for(tags: Mapping[str, Scalar]) -> tuple[Scalar | None, ...]:
        for d in dimensions:
            if d in tags and types.setdefault(d, type(tags[d])) is not type(tags[d]):
                raise ValueError(f'Use one scalar type for dimension {d}')
        return tuple(tags.get(d) for d in dimensions)

    if dimensions:
        for key, row in rows.items():
            grouped[combination_for(row.labels)][key] = row
    for item in expected:
        if not dimensions or set(item) != set(dimensions):
            raise ValueError('Expected groups must specify exactly the group_by dimensions')
        group = CaseLabels(case_ref='', labels=dict(item))
        grouped.setdefault(combination_for(group.labels), {})
    result = []
    for combination, members in grouped.items():
        group = _summarize(members, list(overall.metrics), paired, dict(zip(dimensions, combination)))
        for name in ('task_success', 'check'):
            metric = group.metrics.get(name)
            if not metric or not metric.common:
                continue
            reference = overall.metrics[name].candidate_score
            if metric.distinct < config.weak_subset_min_samples:
                metric.status = 'sparse'
            elif reference is not None:
                gap = reference - metric.candidate_score
                if gap >= config.weak_subset_gap or math.isclose(gap, config.weak_subset_gap):
                    metric.status = 'weak'
        result.append(group)
    return result


def analyze_feedback(
    run_dir: _Path,
    *,
    baseline_dir: _Path | None = None,
    benchmark: str | None = None,
    model: str | None = None,
    baseline_model: str | None = None,
    detail: Literal['summary', 'samples', 'evidence'] = 'summary',
    select: Iterable[SampleMatch | str] | None = None,
    check: Check | None = None,
    verdicts: Iterable[Verdict] | None = None,
    check_id: str | None = None,
    labels: Iterable[CaseLabels] = (),
    group_by: Sequence[str] = (),
    expected_groups: Iterable[Mapping[str, Scalar]] = (),
    subset_weights: _Weights = None,
    task_mode: bool = False,
    tasks: Iterable[TaskBinding] = (),
    facts: AnalysisFactsConfig | None = None,
) -> FeedbackReport:
    """Inspect saved answers without writes or inference.

    A trusted local check receives raw user text and the original answer. Alternatively supply versioned
    verdicts by record_ref. Grouping labels are public dimensions. Select pairs by SampleMatch or request
    evidence for individual record references. Selection never changes denominators.
    Use task_mode for agent runs and supply trusted task identities inline or via tasks.
    """
    paired = baseline_dir is not None
    if detail not in ('summary', 'samples', 'evidence') or (select is not None and detail == 'summary'):
        raise ValueError('Select records only with samples or evidence detail')
    if baseline_model and not paired:
        raise ValueError('baseline_model requires baseline_dir')
    if (check is not None) + (verdicts is not None) != int(check_id is not None):
        raise ValueError('Supply check_id and exactly one of check or verdicts together')
    if check_id is not None:
        TypeAdapter(Code).validate_python(check_id)
    if isinstance(group_by, str) or len(set(group_by)) != len(group_by):
        raise ValueError('group_by must be a sequence of unique dimension names')
    TypeAdapter(list[Code]).validate_python(list(group_by))
    bindings = {}
    for raw in tasks:
        binding = TaskBinding.model_validate(raw)
        task = AgentTask.model_validate(binding.model_dump(exclude={'record_ref'}))
        if not task_mode or bindings.setdefault(binding.record_ref, task) != task:
            raise ValueError('Task bindings require task_mode and a unique identity per record')
    facts = facts or AnalysisFactsConfig()
    candidate, right = _prepare(run_dir, benchmark, model, task_mode, bindings, facts.trace)
    runs, left = [candidate], {}
    if paired:
        baseline, left = _prepare(baseline_dir, benchmark, baseline_model, task_mode, bindings, facts.trace)
        runs.insert(0, baseline)
    keys = _aligned_keys(runs)
    refs = {obs.record_ref for records in (left, right) for _, obs in records.values()}
    if bindings.keys() - refs:
        raise ValueError('Stale or unknown task record_ref')
    decisions = {}
    if verdicts is not None:
        for raw in verdicts:
            item = Verdict.model_validate(raw)
            if item.record_ref not in refs or item.check_id != check_id:
                raise ValueError('Stale or unknown record_ref or wrong check_id')
            if decisions.setdefault(item.record_ref, item) != item:
                raise ValueError('Conflicting verdicts for record_ref')
    tags = defaultdict(dict)
    case_refs = {}
    for key in keys:
        source = candidate.rows.get(key) or runs[0].rows[key]
        ref = _digest([candidate.identity.benchmark, *key[:2], source.expected])
        case_refs[key] = ref
        for records in (left, right):
            if key in records:
                meta = records[key][0].record.sample_score.sample_metadata or {}
                native = CaseLabels(case_ref=ref, labels={d: meta[d] for d in group_by if meta.get(d) is not None})
                _merge(tags[ref], native)
    for raw in labels:
        item = CaseLabels.model_validate(raw)
        if item.case_ref not in tags:
            raise ValueError('Unknown case_ref for labels')
        _merge(tags[item.case_ref], item)

    locations, requested = set(), set()
    for match in select if select is not None else ():
        if isinstance(match, str):
            requested.add(match)
        elif paired and isinstance(match, SampleMatch):
            locations.add((match.subset, match.baseline_index, match.candidate_index))
        else:
            raise ValueError('Select a record_ref or a paired SampleMatch')
    if requested - refs:
        raise ValueError('Unknown record_ref in selection')
    secrets = _env_secrets() if detail == 'evidence' else []
    samples = [] if detail != 'summary' else None
    rows = {}
    for key, ref in case_refs.items():
        a = left[key][1] if key in left else None
        b = right[key][1] if key in right else None
        row = FeedbackSample(
            case_ref=ref,
            subset=key[0],
            generation=key[2],
            labels={d: tags[ref][d] for d in group_by if d in tags[ref]},
            baseline=a,
            candidate=b,
            transitions={},
        )
        rows[key] = row
        location = (key[0], a.index if a else None, b.index if b else None)
        both = select is None or location in locations
        if samples is not None and (both or any(obs and obs.record_ref in requested for obs in (a, b))):
            samples.append(row)
            locations.discard(location)
        for records in (left, right):
            if key in records:
                sample, obs = records[key]
                if check_id is not None:
                    _supplement(sample, obs, check, decisions)
                if detail == 'evidence' and (both or obs.record_ref in requested):
                    obs.evidence = _evidence(sample, secrets, facts.trace)
    if locations:
        raise ValueError('Selected sample locations do not match these runs')
    names = list(next(iter(right.values()))[1].values)
    overall = _summarize(rows, names, paired, {}, subset_weights)
    groups = _groups(rows, group_by, expected_groups, paired, overall, facts)
    return FeedbackReport(paired=paired, check_id=check_id, overall=overall, groups=groups, samples=samples)


def _merge(tags: dict[str, Scalar], item: CaseLabels) -> None:
    for name, value in item.labels.items():
        previous = tags.setdefault(name, value)
        if type(previous) is not type(value) or previous != value:
            raise ValueError(f'Conflicting labels for dimension {name}')
