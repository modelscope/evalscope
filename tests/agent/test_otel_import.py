"""Regression tests for recorded single-agent evidence and the custom scoring example."""

import json
from copy import deepcopy
from pathlib import Path

import pytest

from evalscope import TaskConfig, run_task
from evalscope.analysis.trace.reader import build_view
from evalscope.api.agent.otel import read_recordings
from evalscope.api.agent.trace import EventType
from evalscope.api.analysis.trace import SampleRef
from evalscope.api.evaluator.cache import ReviewResult
from examples.agent.otel_trace_import import FIXTURES, NAME


def _runs() -> list[dict]:
    return [json.loads((FIXTURES / f'{i}.otlp.json').read_text()) for i in range(2)]


def _spans(run: dict) -> list[dict]:
    return run['resourceSpans'][0]['scopeSpans'][0]['spans']


def _attr(span: dict, key: str) -> dict:
    return next(a['value'] for a in span['attributes'] if a['key'] == key)


def _remove(span: dict, key: str) -> None:
    span['attributes'] = [a for a in span['attributes'] if a['key'] != key]


def _messages(span: dict, direction: str) -> list[dict]:
    return _attr(span, f'gen_ai.{direction}.messages')['arrayValue']['values']


def _root(run: dict) -> dict:
    return next(s for s in _spans(run) if s['name'] == 'invoke_agent')


def _file(tmp_path: Path, runs: list[dict]) -> Path:
    path = tmp_path / 'traces.jsonl'
    path.write_text(''.join(json.dumps(run) + '\n' for run in runs))
    return path


def _run(tmp_path: Path, traces: Path, data: Path = FIXTURES / 'cases.jsonl', cache: Path | None = None) -> float:
    config = TaskConfig(
        model='recorded-agent',
        eval_type='mock_llm',
        datasets=[NAME],
        work_dir=str(tmp_path / 'outputs'),
        no_timestamp=True,
        dataset_args={NAME: {'local_path': str(data), 'extra_params': {'trace_path': str(traces)}}},
        use_cache=str(cache) if cache else None,
        rerun_review=bool(cache),
    )
    metric = run_task(config)[NAME].metrics[0]
    assert metric.num == 2
    return metric.num_correct


def _set_output(span: dict, text: str) -> None:
    entry = _attr(span, 'gen_ai.output.messages')['arrayValue']['values'][0]
    parts = next(field['value'] for field in entry['kvlistValue']['values'] if field['key'] == 'parts')
    part = parts['arrayValue']['values'][0]['kvlistValue']['values']
    next(field for field in part if field['key'] == 'content')['value']['stringValue'] = text


def test_trace_totals_require_a_recorded_chat(tmp_path: Path) -> None:
    run = _runs()[0]
    _spans(run)[:] = [_root(run)]
    trace = read_recordings(_file(tmp_path, [run]), 'm')[('default', '0')].trace
    assert trace.total_usage is None


def test_trace_totals_use_all_recorded_chats(tmp_path: Path) -> None:
    results = read_recordings(_file(tmp_path, _runs()), 'm')
    for index, expected in [('0', (49, 21, 70)), ('1', (47, 19, 66))]:
        usage = results[('default', index)].trace.total_usage
        assert usage is not None
        assert (usage.input_tokens, usage.output_tokens, usage.total_tokens) == expected


def test_zero_token_counts_are_reported(tmp_path: Path) -> None:
    run = _runs()[0]
    for span in _spans(run):
        if span['name'] == 'chat':
            for key in ('gen_ai.usage.input_tokens', 'gen_ai.usage.output_tokens'):
                _attr(span, key)['intValue'] = '0'
    trace = read_recordings(_file(tmp_path, [run]), 'm')[('default', '0')].trace
    assert trace.total_usage is not None
    assert trace.total_usage.total_tokens == 0


@pytest.mark.parametrize('position', [0, 1])
@pytest.mark.parametrize('remove_both', [False, True])
def test_incomplete_token_usage_keeps_event_evidence(tmp_path: Path, position: int, remove_both: bool) -> None:
    run = _runs()[0]
    chat = [s for s in _spans(run) if s['name'] == 'chat'][position]
    _remove(chat, 'gen_ai.usage.output_tokens')
    if remove_both:
        _remove(chat, 'gen_ai.usage.input_tokens')

    trace = read_recordings(_file(tmp_path, [run]), 'm')[('default', '0')].trace
    assert trace.total_usage is None
    events = [e for e in trace.events if e.type == EventType.MODEL_GENERATE]
    expected = None if remove_both else {'input': [18, 31][position]}
    assert events[position].token_usage == expected


@pytest.mark.parametrize('result_source', ['both', 'chat', 'span', 'no_tool_span', 'no_model_call'])
def test_score_and_native_trace_view(tmp_path: Path, result_source: str) -> None:
    runs = _runs()
    tool = next(s for s in _spans(runs[0]) if s['name'].startswith('execute_tool'))
    final = [s for s in _spans(runs[0]) if s['name'] == 'chat'][-1]
    if result_source == 'chat':
        _remove(tool, 'gen_ai.tool.call.result')
    if result_source == 'span':
        _attr(final, 'gen_ai.input.messages')['arrayValue']['values'].pop()
    if result_source == 'no_tool_span':
        _spans(runs[0]).remove(tool)
    if result_source == 'no_model_call':
        _spans(runs[0]).remove(next(s for s in _spans(runs[0]) if s['name'] == 'chat'))
    assert _run(tmp_path, _file(tmp_path, runs)) == 2
    review_path = next((tmp_path / 'outputs' / 'reviews').rglob('*.jsonl'))
    record = next(
        r for line in review_path.read_text().splitlines() if (r := ReviewResult.model_validate_json(line)).index == 0
    )
    ref = SampleRef(run_dir=str(tmp_path), model='recorded-agent', benchmark=NAME, subset='default', index=0)
    view = build_view(record, ref)
    assert len(view.tool_calls) == 1
    call = view.tool_calls[0]
    assert (call.call_id, call.result_text) == ('call_weather_1', 'rainy')
    assert call.call_event_index is not None and call.result_event_index is not None
    assert record.agent_trace.trial_id == _root(runs[0])['traceId']
    message_ids = {m.id for m in record.messages}
    assert all(
        e.message_id in message_ids
        for e in record.agent_trace.events
        if e.type in {EventType.MODEL_GENERATE, EventType.TOOL_CALL, EventType.TOOL_RESULT}
    )


def test_agent_return_wins_over_background_chat(tmp_path: Path) -> None:
    runs = _runs()
    root = _root(runs[0])
    final = [s for s in _spans(runs[0]) if s['name'] == 'chat'][-1]
    auxiliary = deepcopy(final)
    auxiliary['spanId'] = '0123456789abcdef'
    auxiliary['startTimeUnixNano'] = final['endTimeUnixNano']
    auxiliary['endTimeUnixNano'] = root['endTimeUnixNano']
    _set_output(auxiliary, 'Audit note recorded.')
    _spans(runs[0]).append(auxiliary)
    assert _run(tmp_path, _file(tmp_path, runs)) == 2


@pytest.mark.parametrize('has_current_call', [False, True])
def test_prompt_examples_cannot_supply_scoring_evidence(tmp_path: Path, has_current_call: bool) -> None:
    weather, capital = _runs()
    demo = [s for s in _spans(weather) if s['name'] == 'chat']
    history = [*_messages(demo[0], 'input'), *_messages(demo[0], 'output'), _messages(demo[1], 'input')[-1]]
    chats = [s for s in _spans(capital) if s['name'] == 'chat']
    if not has_current_call:
        _spans(capital)[:] = [chats[-1], _root(capital)]
        _messages(chats[-1], 'input').pop()
    for chat in chats:
        _messages(chat, 'input')[:0] = history
    _set_output(_root(capital), 'rainy')
    cases = tmp_path / 'cases.jsonl'
    cases.write_text((FIXTURES / 'cases.jsonl').read_text().replace('"answer":"Paris"', '"answer":"rainy"'))
    trace = _file(tmp_path, [weather, capital])
    if not has_current_call:
        with pytest.raises(ValueError, match='Missing tool evidence for default/1'):
            _run(tmp_path, trace, cases)
        return
    assert _run(tmp_path, trace, cases) == 1
    result = read_recordings(trace, 'm')[('default', '1')]
    assert [m.text for m in result.messages if m.role == 'user'] == ['What is the capital of France?']
    assert [e.payload['id'] for e in result.trace.events if e.type == EventType.TOOL_CALL] == ['call_capital_1']


@pytest.mark.parametrize('model_args', ['omitted', 'identical', 'empty', 'different'])
def test_tool_span_arguments_are_merged_when_recorded(tmp_path: Path, model_args: str) -> None:
    run = _runs()[0]
    first_chat = next(s for s in _spans(run) if s['name'] == 'chat')
    tool = next(s for s in _spans(run) if s['name'].startswith('execute_tool'))
    entry = _messages(first_chat, 'output')[0]['kvlistValue']['values']
    parts = next(f['value'] for f in entry if f['key'] == 'parts')['arrayValue']['values']
    fields = parts[0]['kvlistValue']['values']
    arguments = next(f for f in fields if f['key'] == 'arguments')
    tool['attributes'].append({'key': 'gen_ai.tool.call.arguments', 'value': deepcopy(arguments['value'])})
    if model_args == 'omitted':
        fields.remove(arguments)
    elif model_args == 'empty':
        arguments['value'] = {'kvlistValue': {}}
    elif model_args == 'different':
        arguments['value'] = {'stringValue': '{"city":"London"}'}
    trace = _file(tmp_path, [run])
    if model_args in {'empty', 'different'}:
        with pytest.raises(ValueError, match='Conflicting tool details'):
            read_recordings(trace, 'm')
        return
    result = read_recordings(trace, 'm')[('default', '0')]
    event = next(e for e in result.trace.events if e.type == EventType.TOOL_CALL)
    message = next(m for m in result.messages if m.id == event.message_id)
    assert message.tool_calls[0].function.arguments == event.payload['arguments'] == {'city': 'Paris'}


def test_prompt_and_current_run_cannot_reuse_a_call_id(tmp_path: Path) -> None:
    run = _runs()[0]
    chat = next(s for s in _spans(run) if s['name'] == 'chat')
    _messages(chat, 'input').insert(0, deepcopy(_messages(chat, 'output')[0]))
    with pytest.raises(ValueError, match='already used in the input history'):
        read_recordings(_file(tmp_path, [run]), 'm')


def test_prompt_result_before_the_question_cannot_complete_a_recorded_call(tmp_path: Path) -> None:
    run = _runs()[0]
    spans = _spans(run)
    spans.remove(next(s for s in spans if s['name'].startswith('execute_tool')))
    final = [s for s in spans if s['name'] == 'chat'][-1]
    history = _messages(final, 'input')
    history.insert(0, history.pop())
    with pytest.raises(ValueError, match='precedes the recorded question'):
        read_recordings(_file(tmp_path, [run]), 'm')


@pytest.mark.parametrize(
    'fault',
    [
        'no_output',
        'blank',
        'failed',
        'unfinished',
        'candidates',
        'multiple_runs',
        'tool_conflict',
        'missing_result',
        'no_root',
        'wrong_parent',
    ],
)
def test_incomplete_or_ambiguous_evidence_fails(tmp_path: Path, fault: str) -> None:
    runs = _runs()
    root = _root(runs[0])
    tool = next(s for s in _spans(runs[0]) if s['name'].startswith('execute_tool'))
    final = [s for s in _spans(runs[0]) if s['name'] == 'chat'][-1]
    if fault == 'no_output':
        _remove(root, 'gen_ai.output.messages')
    elif fault == 'blank':
        _set_output(root, '  ')
    elif fault == 'failed':
        root['status'] = {'code': 2}
    elif fault == 'unfinished':
        root.pop('endTimeUnixNano')
    elif fault == 'candidates':
        _attr(root, 'gen_ai.output.messages')['arrayValue']['values'] *= 2
    elif fault == 'multiple_runs':
        _attr(_root(runs[1]), 'evalscope.sample_id')['stringValue'] = '0'
    elif fault == 'tool_conflict':
        _attr(tool, 'gen_ai.tool.call.result')['stringValue'] = 'snow'
    elif fault == 'missing_result':
        _remove(tool, 'gen_ai.tool.call.result')
        _attr(final, 'gen_ai.input.messages')['arrayValue']['values'].pop()
    elif fault == 'no_root':
        _spans(runs[0]).remove(root)
    else:
        tool['parentSpanId'] = 'aaaaaaaaaaaaaaaa'
    with pytest.raises(ValueError, match='Trace '):
        read_recordings(_file(tmp_path, runs), 'recorded-agent')


def test_wrong_answer_is_scored(tmp_path: Path) -> None:
    runs = _runs()
    _set_output(_root(runs[0]), 'It is sunny.')
    assert _run(tmp_path, _file(tmp_path, runs)) == 1


def test_changed_question_rejected_on_import_and_re_review(tmp_path: Path) -> None:
    trace = _file(tmp_path, _runs())
    assert _run(tmp_path, trace) == 2
    cases = tmp_path / 'cases.jsonl'
    cases.write_text(
        (FIXTURES / 'cases.jsonl')
        .read_text()
        .replace('What is the capital of France?', 'Which city hosted the 2024 Summer Olympics?')
    )
    for cache in (None, tmp_path / 'outputs'):
        with pytest.raises(ValueError, match='does not match default/1'):
            _run(tmp_path if cache else tmp_path / 'fresh', trace, cases, cache)


def test_re_review_uses_complete_saved_evidence(tmp_path: Path) -> None:
    trace = _file(tmp_path, _runs())
    assert _run(tmp_path, trace) == 2
    trace.unlink()
    cases = tmp_path / 'cases.jsonl'
    cases.write_text((FIXTURES / 'cases.jsonl').read_text().replace('"answer":"rainy"', '"answer":"sunny"'))
    output = tmp_path / 'outputs'
    assert _run(tmp_path, trace, cases, output) == 1
    pred = next((output / 'predictions').rglob('*.jsonl'))
    pred.write_text(pred.read_text().splitlines()[0] + '\n')
    with pytest.raises(ValueError, match='Incomplete saved predictions'):
        _run(tmp_path, trace, cases, output)


def test_re_review_rejects_tool_evidence_without_a_source_span(tmp_path: Path) -> None:
    trace = _file(tmp_path, _runs())
    assert _run(tmp_path, trace) == 2
    output = tmp_path / 'outputs'
    pred = next((output / 'predictions').rglob('*.jsonl'))
    rows = [json.loads(line) for line in pred.read_text().splitlines()]
    for row in rows:
        for event in row['agent_trace']['events']:
            if event['type'] == EventType.TOOL_CALL:
                del event['payload']['span_id']
    pred.write_text(''.join(json.dumps(row) + '\n' for row in rows))
    trace.unlink()
    review = next((output / 'reviews').rglob('*.jsonl'))
    before = review.read_bytes()
    with pytest.raises(ValueError, match='Tool observation without a recorded source call'):
        _run(tmp_path, trace, cache=output)
    assert review.read_bytes() == before


def test_collector_can_split_one_trace_across_writes(tmp_path: Path) -> None:
    run = _runs()[0]
    envelopes = []
    for span in reversed(_spans(run)):
        envelopes.append({'resourceSpans': [{'scopeSpans': [{'spans': [span]}]}]})
    result = read_recordings(_file(tmp_path, envelopes), 'm')[('default', '0')]
    events = result.trace.events
    assert [e.step for e in events if e.type == EventType.MODEL_GENERATE] == [0, 1]
    assert [e.step for e in events if e.type in {EventType.TOOL_CALL, EventType.TOOL_RESULT}] == [0, 0]
    assert events[0].type == EventType.RUN_START and events[-1].type == EventType.RUN_END


def test_sdk_fixture_has_the_recorded_root_evidence() -> None:
    from importlib.metadata import version
    from importlib.util import module_from_spec, spec_from_file_location

    pytest.importorskip('opentelemetry.sdk')
    if version('opentelemetry-sdk') != '1.45.2':
        pytest.skip('Fixture generator uses OpenTelemetry SDK 1.45.2')
    spec = spec_from_file_location('otel_fixture_generator', FIXTURES / '_generate.py')
    generator = module_from_spec(spec)
    spec.loader.exec_module(generator)
    for name, recorder in generator.RUNS.items():
        actual = generator.build_payload(recorder)
        stored = json.loads((FIXTURES / name).read_text())
        for source, committed in zip(_spans(actual), _spans(stored), strict=True):
            assert (source['name'], source['attributes']) == (committed['name'], committed['attributes'])


def test_non_genai_instrumentation_within_a_recorded_run(tmp_path: Path) -> None:
    runs = _runs()
    span = deepcopy(_root(runs[0]))
    span.update(spanId='ff00ff00ff00ff00', name='HTTP GET', parentSpanId=_root(runs[0])['spanId'], attributes=[])
    _spans(runs[0]).append(span)
    assert _run(tmp_path, _file(tmp_path, runs)) == 2


def test_incomplete_cache_does_not_replace_existing_review(tmp_path: Path) -> None:
    trace = _file(tmp_path, _runs())
    assert _run(tmp_path, trace) == 2
    output = tmp_path / 'outputs'
    review = next((output / 'reviews').rglob('*.jsonl'))
    before = review.read_bytes()
    pred = next((output / 'predictions').rglob('*.jsonl'))
    pred.unlink()
    with pytest.raises(ValueError, match='Incomplete saved predictions'):
        _run(tmp_path, trace, cache=output)
    assert review.read_bytes() == before


def test_fresh_import_cannot_append_to_prior_predictions(tmp_path: Path) -> None:
    trace = _file(tmp_path, _runs())
    assert _run(tmp_path, trace) == 2
    pred = next((tmp_path / 'outputs' / 'predictions').rglob('*.jsonl'))
    before = pred.read_bytes()
    with pytest.raises(ValueError, match='Fresh import requires'):
        _run(tmp_path, trace)
    assert pred.read_bytes() == before
