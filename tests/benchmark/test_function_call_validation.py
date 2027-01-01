"""Tool payload errors must survive parsing, caching and schema-score aggregation."""

from concurrent.futures import ThreadPoolExecutor
from typing import Any

import pytest
from openai.types.chat import ChatCompletionMessage

from evalscope.api.benchmark import FunctionCallAdapter
from evalscope.api.evaluator import TaskState
from evalscope.api.messages import ChatMessageAssistant, Content, ContentReasoning
from evalscope.api.metric import SampleScore
from evalscope.api.model import ChatCompletionChoice, ModelOutput
from evalscope.api.registry import get_benchmark
from evalscope.config import TaskConfig
from evalscope.models.utils.openai import chat_tool_calls_from_openai
from evalscope.report import Report

BENCHMARKS = ['general_fc', 'k2_verifier', 'minimax_verifier']
CASES = [
    pytest.param(['{}'], 1, id='valid-optional-empty'),
    pytest.param(['{"query": "weather"}'], 1, id='valid-argument'),
    pytest.param(['{"query": 123}'], 0, id='wrong-type'),
    pytest.param(['{"query":'], 0, id='truncated-json'),
    pytest.param(['{"query": "weather",}'], 0, id='malformed-json'),
    pytest.param(['{}', '{"query":'], 0, id='mixed-parallel-calls'),
    pytest.param([], 0, id='empty-call-list'),
    pytest.param(None, 0, id='missing-call-list'),
]


@pytest.fixture(params=BENCHMARKS)
def adapter(request: pytest.FixtureRequest) -> FunctionCallAdapter:
    name = request.param
    return get_benchmark(name, TaskConfig(model='mock', datasets=[name]))


def make_state(
    adapter: FunctionCallAdapter,
    arguments: list[str] | None,
    *,
    required: bool = False,
    stop_reason: str = 'tool_calls',
    expected_call: bool = True,
    cached_output: bool = False,
    sample_id: int = 0,
    tools: list[dict[str, Any]] | None = None,
) -> TaskState:
    tools = tools if tools is not None else [{
        'type': 'function', 'function': {
            'name': 'search', 'description': 'Search with an optional query.',
            'parameters': {'type': 'object', 'properties': {'query': {'type': 'string'}},
                           'required': ['query'] if required else []},
        },
    }]
    sample = adapter.record_to_sample({
        'messages': [{'role': 'user', 'content': 'Search for something.'}],
        'tools': tools, 'should_call_tool': expected_call, 'expected_tool_call': expected_call,
    })
    sample.id = sample_id
    raw_message = ChatCompletionMessage.model_validate({
        'role': 'assistant', 'content': None,
        'tool_calls': None if arguments is None else [
            {'id': f'call-{i}', 'type': 'function', 'function': {
                'name': tools[0]['function']['name'], 'arguments': value,
            }} for i, value in enumerate(arguments)
        ],
    })
    calls = chat_tool_calls_from_openai(raw_message, sample.tools)
    message = ChatMessageAssistant(content='', tool_calls=calls)
    output = ModelOutput(model='mock', choices=[ChatCompletionChoice(message=message, stop_reason=stop_reason)])
    if cached_output:
        output = ModelOutput.model_validate_json(output.model_dump_json())
    return TaskState(model='mock', sample=sample, output=output, completed=True)


def schema_score(adapter: FunctionCallAdapter, scores: list[SampleScore]) -> float:
    return next(item.score for item in adapter.aggregate_scores(scores) if item.metric_name == 'schema_accuracy')


@pytest.mark.parametrize(('arguments', 'expected'), CASES)
@pytest.mark.parametrize('cached_output', [False, True], ids=['parsed', 'cached-output'])
def test_tool_payload_validity(
    adapter: FunctionCallAdapter, arguments: list[str] | None, expected: int, cached_output: bool
) -> None:
    state = make_state(adapter, arguments, cached_output=cached_output)
    score = adapter.calculate_metrics(state)
    assert schema_score(adapter, [score]) == expected
    if adapter.name != 'minimax_verifier':
        assert score.score.value['successful_tool_call'] == expected
        assert score.score.value['finish_reason_tool_call'] == 1
        if not expected:
            assert score.score.metadata['error_reason']
    else:
        assert score.score.value['tool_calls_schema_valid'] == expected
        assert score.score.value['tool_calls_match'] == 1
    if adapter.name == 'general_fc':
        assert score.score.value['passed'] == bool(expected)
    calls = state.output.message.tool_calls or []
    if arguments and any(value.endswith((':', ',}')) for value in arguments):
        assert any(call.parse_error for call in calls)


@pytest.mark.parametrize(('arguments', 'expected'), [(['{}'], 0), (['{"query": "weather"}'], 1)])
def test_required_arguments_remain_enforced(
    adapter: FunctionCallAdapter, arguments: list[str], expected: int
) -> None:
    score = adapter.calculate_metrics(make_state(adapter, arguments, required=True))
    assert schema_score(adapter, [score]) == expected


def test_normal_no_call_is_not_a_validation_error(adapter: FunctionCallAdapter) -> None:
    score = adapter.calculate_metrics(make_state(adapter, None, stop_reason='stop', expected_call=False))
    assert not (score.score.metadata or {}).get('error_reason')
    assert schema_score(adapter, [score]) == 0
    if adapter.name == 'general_fc':
        assert score.score.value['passed'] is True
    elif adapter.name == 'minimax_verifier':
        assert score.score.value['tool_calls_match'] == 1
    else:
        assert score.score.value['finish_reason_tool_call'] == 0


def test_inference_error_cannot_become_a_valid_call(adapter: FunctionCallAdapter) -> None:
    state = make_state(adapter, ['{}'])
    state.output.error = 'provider failed'
    assert schema_score(adapter, [adapter.calculate_metrics(state)]) == 0


@pytest.mark.parametrize('mode', ['serial', 'concurrent', 'cached-reviews'])
def test_mixed_run_scores_and_reports_only_valid_calls(adapter: FunctionCallAdapter, mode: str) -> None:
    arguments = [['{}'], ['{"query": "weather"}'], ['{"query": 123}'], ['{"query":'], [], ['{}', '{"query":']]
    states = [make_state(adapter, value, sample_id=i) for i, value in enumerate(arguments)]
    if mode == 'concurrent':
        with ThreadPoolExecutor(max_workers=4) as pool:
            scores = list(pool.map(adapter.calculate_metrics, states))
    else:
        scores = [adapter.calculate_metrics(state) for state in states]
    if mode == 'cached-reviews':
        scores = [SampleScore.model_validate_json(score.model_dump_json()) for score in reversed(scores)]
    assert schema_score(adapter, scores) == pytest.approx(2 / 6)
    aggregates = adapter.aggregate_scores(scores)
    report = adapter.generate_report({'default': aggregates}, model_name='mock', output_dir='')
    serialized = report.model_dump_json()
    restored = Report.model_validate_json(serialized)
    metric = next(metric for metric in restored.metrics if metric.identity.name == 'schema_accuracy')
    assert metric.score == pytest.approx(round(2 / 6, 4))
    # All six responses declare a tool call; payload validity must not change this decision metric.
    assert report.score == 1.0


def test_general_fc_pools_decisions_and_schema_attempts_across_subsets() -> None:
    adapter = get_benchmark('general_fc', TaskConfig(model='mock', datasets=['general_fc']))
    hit = adapter.calculate_metrics(make_state(adapter, ['{}']))
    extra = adapter.calculate_metrics(make_state(adapter, ['{"query": 123}'], expected_call=False))
    miss = adapter.calculate_metrics(make_state(adapter, None, stop_reason='stop'))
    adapter.category_map.update({'first': ['mixed'], 'rest': ['mixed'], 'silent': ['other']})
    scores = {
        'first': adapter.aggregate_scores([hit]),
        'rest': adapter.aggregate_scores([extra, miss]),
        'silent': adapter.aggregate_scores([miss]),
    }
    report = adapter.generate_report(scores, model_name='mock', output_dir='')
    restored = Report.model_validate_json(report.model_dump_json())
    metrics = {m.identity.name: m for m in restored.metrics}
    assert restored.score == 0.4  # One true positive, one false positive and two misses.
    assert metrics['count_finish_reason_tool_call'].score == 2
    assert metrics['count_successful_tool_call'].score == 1
    assert metrics['schema_accuracy'].score == 0.5
    mixed = next(c for c in metrics['tool_call_f1'].categories if c.name == ('mixed',))
    assert mixed.score == 0.5
    assert metrics['tool_call_f1'].macro_score == 0.25
    assert restored.num == 4


def test_evaluation_version_changes_with_scoring(adapter: FunctionCallAdapter) -> None:
    assert adapter.benchmark_meta.evaluation_version == ('v1.1' if adapter.name == 'k2_verifier' else 'v1.2')


@pytest.mark.parametrize(('arguments', 'expected'), [
    (['{"command": ["ls", "-l"]}'], 1),
    (['{"command": ["ls -l"]}'], 0),
])
def test_minimax_command_array_check_is_preserved(arguments: list[str], expected: int) -> None:
    adapter = get_benchmark('minimax_verifier', TaskConfig(model='mock', datasets=['minimax_verifier']))
    tools = [{'type': 'function', 'function': {
        'name': 'execute', 'description': 'Execute an array command.', 'parameters': {
            'type': 'object', 'properties': {'command': {'type': 'array', 'items': {'type': 'string'}}},
            'required': ['command'],
        },
    }}]
    assert schema_score(adapter, [adapter.calculate_metrics(make_state(adapter, arguments, tools=tools))]) == expected


def minimax_text_rates(
    check_type: str, replies: list[str | list[Content]], names: tuple[str, ...] = ('zone', 'amount', 'currency')
) -> dict[str, tuple[float, int]]:
    """Score text replies to rows of one `check_type`; return each metric's rate and denominator."""
    adapter = get_benchmark('minimax_verifier', TaskConfig(model='mock', datasets=['minimax_verifier']))
    tools = [{'type': 'function', 'function': {
        'name': 'pay', 'description': 'Pay an invoice.',
        'parameters': {'type': 'object', 'properties': {name: {'type': 'string'} for name in names}},
    }}]
    scores = []
    for sample_id, reply in enumerate(replies):
        sample = adapter.record_to_sample({
            'messages': [{'role': 'user', 'content': 'List the parameters of the tool in order.'}],
            'tools': tools, 'check_type': [check_type],
        })
        sample.id = sample_id
        output = ModelOutput.from_content('mock', reply)
        scores.append(adapter.calculate_metrics(TaskState(model='mock', sample=sample, output=output, completed=True)))
    return {item.metric_name: (item.score, item.num) for item in adapter.aggregate_scores(scores)}


@pytest.mark.parametrize(('reply', 'expected'), [
    ('zone, amount, currency', (1.0, 1)),
    ('zone, amount', (1.0, 1)),
    ('amount, currency, zone', (0.0, 1)),
    ('The first parameter is zone.', (0.0, 1)),
    ('I cannot see any parameters.', (0.0, 1)),
    ('', (0.0, 0)),
    ([ContentReasoning(reasoning='zone, amount, currency')], (0.0, 0)),
])
def test_minimax_scenario_check_counts_every_reply_with_content(
    reply: str | list[Content], expected: tuple[float, int]
) -> None:
    """As in upstream ScenarioCheckValidator, naming fewer than two parameters fails instead of being skipped."""
    assert minimax_text_rates('scenario_check', [reply])['scenario_check_pass_rate'] == expected


def test_minimax_scenario_check_skips_a_tool_with_one_parameter() -> None:
    """One parameter has no order, so even a correct reply could never pass."""
    rates = minimax_text_rates('scenario_check', ['zone', 'I cannot see any parameters.'], names=('zone',))
    assert rates['scenario_check_pass_rate'] == (0.0, 0)


@pytest.mark.parametrize(('check_type', 'metric', 'failing_reply'), [
    ('contains_russian_characters_unicode', 'language_following_success_rate', 'Привет'),
    ('repeat_n_gram', 'repeat_ngram_pass_rate', 'abcabcabcabc'),
])
def test_minimax_text_checks_skip_replies_without_content(check_type: str, metric: str, failing_reply: str) -> None:
    """As in upstream, a reply without content is not checked, so it cannot raise the pass rate."""
    reasoning_only = [ContentReasoning(reasoning='Hm.')]
    assert minimax_text_rates(check_type, ['', reasoning_only, failing_reply, 'Fine.'])[metric] == (0.5, 2)
