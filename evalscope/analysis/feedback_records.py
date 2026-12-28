"""Read-only identities, task measurements and evidence for saved evaluations."""

from collections.abc import Callable, Mapping
from math import isfinite
from pathlib import Path
from typing import Annotated

from pydantic import AfterValidator, BaseModel, ConfigDict, StrictBool, StringConstraints

from evalscope.api.analysis import SampleRef
from evalscope.api.analysis.config import TraceAnalysisConfig

from .compare import _digest, _generation, _identity, _Key, _Outcome, _Path, _read_run, _Run
from .inputs import SampleInput
from .trace.export import redact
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

    model_config = ConfigDict(extra='forbid')
    record_ref: str
    check_id: Code
    verdict: StrictBool | None
    reason: Code | None = None


class AgentTask(BaseModel):
    """Trusted task identity. Environment includes initial state and permissions."""

    model_config = ConfigDict(extra='forbid', str_strip_whitespace=True, str_min_length=1, hide_input_in_errors=True)
    case_id: str
    context: str
    environment: str
    verifier: str
    scope: str
    version: Code


class TaskBinding(AgentTask):
    """Supply missing task metadata by a previously exported record reference."""

    record_ref: str


class Evidence(BaseModel):
    """Bounded visible text. No reasoning blocks, raw tool arguments or arbitrary metadata."""

    prompt: str
    answer: str | None
    explanation: str
    tools: list[str]
    findings: list[str]
    truncated: bool


class Observation(BaseModel):
    """One side of an observation, without source paths or raw text by default."""

    record_ref: str
    index: int
    version: str | None = None
    prompt_ref: str
    lineage_ref: str | None = None
    pairing_error: str | None = None
    values: dict[str, bool | float | None]
    unknown: dict[str, str]
    reason: str | None = None
    evidence: Evidence | None = None


def _prompt(sample: SampleInput) -> str:
    return '\n'.join(
        m.text for m in sample.record.messages if m.role == 'user' and not getattr(m, 'tool_call_id', None)
    )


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


def _evidence(sample: SampleInput, secrets: list[str], config: TraceAnalysisConfig) -> Evidence:
    remaining = config.max_evidence_chars_per_case
    truncated = False

    def excerpt(text: str) -> str:
        nonlocal remaining, truncated
        clean = redact(text, secrets)
        limit = min(remaining, 1500)
        if len(clean) > limit:
            truncated = True
            # Long retrieval prompts often end with the question, and answers with the final verdict.
            half = (limit - 1) // 2
            clean = clean[:half] + '…' + clean[-half:] if half > 0 else clean[:limit]
        remaining -= len(clean)
        return clean

    answer = _answer(sample)
    prompt = excerpt(_prompt(sample))
    answer = excerpt(answer) if answer is not None else None
    explanation = excerpt(sample.record.sample_score.score.explanation or '')
    findings = []
    for finding in sample.case.findings:
        if not remaining:
            truncated = True
            break
        findings.append(excerpt(f'{finding.category.value}: ' + ' '.join(e.excerpt for e in finding.evidence)))
    tools = []
    if sample.case.tool_call_count:
        ref = SampleRef(run_dir='', benchmark='', model='', **sample.key.model_dump())
        for call in build_view(sample.record, ref).tool_calls:
            if not remaining:
                truncated = True
                break
            tools.append(excerpt(f'{call.step}: {call.name} {call.error_type or ""} {call.result_text or ""}'))
    return Evidence(
        prompt=prompt, answer=answer, explanation=explanation, findings=findings, tools=tools, truncated=truncated
    )


def _measurements(sample: SampleInput, benchmark: str, task_mode: bool) -> dict[str, bool | float | None]:
    case = sample.case
    valid = sample.record.sample_score.score.status.is_usable
    passed = case.outcome.task_success
    if benchmark == 'recorded_agent' and case.outcome.source != 'provider':
        exact = case.score_value.get('exact_match')
        passed = bool(exact) if valid and exact in (0, 1) else None
    values = {'task_success': passed}
    if not task_mode:
        return values
    values['safety_violation'] = case.outcome.safety_violation
    trace = sample.record.agent_trace
    metadata = {
        **(sample.record.sample_score.sample_metadata or {}),
        **(sample.record.sample_score.score.metadata or {}),
    }
    for name in ('duration_ms', 'historical_tokens', 'tool_calls', 'known_tools', 'successful_tools'):
        value = metadata.get(name)
        values[name] = value if type(value) in (int, float) and isfinite(value) and value >= 0 else None
    if trace is not None:
        if values['tool_calls'] is None and case.tool_call_count:
            values['tool_calls'] = case.tool_call_count
        if 'historical_tokens' not in metadata and trace.total_usage and trace.total_usage.total_tokens > 0:
            values['historical_tokens'] = trace.total_usage.total_tokens
    for name in ('tool_success', 'tool_coverage', 'f1'):
        value = case.score_value.get(name)
        values[name] = value if valid and value is not None and isfinite(value) else None
    return values


def _prepare(
    path: _Path,
    benchmark: str | None,
    model: str | None,
    task_mode: bool,
    tasks: Mapping[str, AgentTask],
    trace: TraceAnalysisConfig,
) -> tuple[_Run, dict[_Key, tuple[SampleInput, Observation]]]:
    model, identity, inputs = _read_run(path, benchmark, model, task_mode=task_mode, trace=trace)
    name = identity.benchmark
    source = _digest([str(Path(path).resolve()), model, name, identity.checkpoint, sorted(identity.settings.items())])
    rows = {}
    records = {}
    versions = set()
    for sample in inputs.samples:
        record = sample.record
        subset, index = sample.key.subset, sample.key.index
        meta = record.sample_score.sample_metadata or {}
        # ChatMessage assigns random IDs even when the source did not persist them.
        content = record.model_dump(mode='json', exclude_unset=True, exclude={'messages': {'__all__': {'id'}}})
        ref = _digest([source, subset, index, content])
        task = tasks.get(ref)
        if task_mode:
            if 'feedback_task' in meta:
                native = AgentTask.model_validate(meta['feedback_task'])
                if task and task != native:
                    raise ValueError('Conflicting task metadata for the same record')
                task = native
            repeat = _generation(sample, inputs.repeats)
            if task:
                versions.add(task.version)
                scope = meta.get('scope', (record.sample_score.score.metadata or {}).get('scope'))
                if name == 'recorded_agent' and bool(scope) != (task.scope != 'root'):
                    raise ValueError('Task scope does not match the recorded selection')
                key = (subset, _digest(task.case_id), repeat)
                expected = _digest(
                    [
                        task.context,
                        task.environment,
                        task.verifier,
                        task.scope,
                        record.target,
                        [m.text for m in record.messages if m.role == 'system'],
                        _prompt(sample),
                        record.agent_trace.environment if record.agent_trace else None,
                    ]
                )
            else:
                # A trace key or physical index is never a cross-run task identity.
                key, expected = (subset, ref, repeat), ref
        else:
            key, expected = _identity(sample, inputs.repeats)
        if key in rows:
            raise ValueError(f'Ambiguous duplicate question at {sample.key}')
        values = _measurements(sample, name, task_mode)
        unknown = {k: 'unobserved' for k, v in values.items() if v is None}
        if values['task_success'] is None:
            status = record.sample_score.score.status
            unknown['task_success'] = status.value if not status.is_usable else 'unknown_outcome'
        observation = Observation(
            record_ref=ref,
            index=index,
            version=task.version if task else None,
            values=values,
            unknown=unknown,
            prompt_ref=_digest(_prompt(sample)),
            lineage_ref=_digest(meta['lineage_id']) if meta.get('lineage_id') not in (None, '') else None,
            pairing_error='missing_task' if task_mode and not task else None,
        )
        records[key] = (sample, observation)
        rows[key] = _Outcome(index=index, expected=expected, passed=values['task_success'])
    if len(versions) > 1:
        raise ValueError('Expected a single workflow version per run')
    return _Run(identity=identity, model=model, rows=rows, sources=set()), records


def _supplement(
    sample: SampleInput, observation: Observation, check: Check | None, verdicts: Mapping[str, Verdict]
) -> None:
    if check is not None:
        answer = _answer(sample)
        prompt = _prompt(sample)
        result = check(prompt, answer) if answer is not None and prompt.strip() else None
        if result is not None and type(result) is not bool:
            raise TypeError('A check must return bool or None')
        reason = 'missing_text' if answer is None or not prompt.strip() else 'undecided'
    else:
        item = verdicts.get(observation.record_ref)
        result = item.verdict if item else None
        observation.reason = item.reason if item else None
        reason = 'undecided' if item else 'not_submitted'
    observation.values['check'] = result
    if result is None:
        observation.unknown['check'] = reason
