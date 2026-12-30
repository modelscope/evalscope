"""Trace intake and replay never run the evaluated harness."""

import gzip
import json
from pathlib import Path
from typing import Any

import pytest
from flask.testing import FlaskClient

from evalscope.service.app import create_app
from evalscope.trace import TraceStore
from evalscope.trace.convert import otlp, read_file
from evalscope.trace.evaluation import Evidence, facts, read_snapshot, snapshot

AUTH = {'Authorization': 'Bearer project-token'}
TRACE = '1' * 32


def span(i: int, parent: int, kind: str, code: int = 0, **attrs: Any) -> dict:
    attrs['openinference.span.kind'] = kind
    return {
        'name': f'node-{i}',
        'traceId': TRACE,
        'spanId': f'{i:016x}',
        'parentSpanId': f'{parent:016x}' if parent else '',
        'startTimeUnixNano': '1',
        'endTimeUnixNano': '2',
        'status': {'code': code},
        'attributes': [
            {'key': k, 'value': {'intValue' if type(v) is int else 'stringValue': v}} for k, v in attrs.items()
        ],
    }


def batch(*spans: dict) -> dict:
    return {'resourceSpans': [{'scopeSpans': [{'scope': {'name': 'test'}, 'spans': list(spans)}]}]}


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> FlaskClient:
    monkeypatch.setenv('EVALSCOPE_TRACE_TOKEN', 'project-token')
    monkeypatch.setenv('EVALSCOPE_TRACE_DIR', str(tmp_path / 'store'))
    return create_app(outputs=str(tmp_path)).test_client()


def test_ingest_and_score(client: FlaskClient, tmp_path: Path) -> None:
    data = batch(
        span(3, 2, 'TOOL', 1),
        span(4, 1, 'AGENT'),
        span(5, 4, 'TOOL', 2),
        span(6, 2, 'TOOL'),
        span(1, 0, 'AGENT'),
        span(2, 1, 'AGENT', **{'input.value': 'question', 'output.value': 'answer', 'api_key': 'fake-key'}),
    )
    assert client.post('/v1/traces', json=data).status_code == 401
    assert not (tmp_path / 'store').exists()
    for _ in range(2):
        res = client.post('/v1/traces', json=data, headers=AUTH)
        assert res.status_code == 200 and res.json == {}
    records = client.get('/api/v1/traces', headers=AUTH).json['records']
    assert len(records) == 1 and records[0]['spans'] == 6
    assert not (tmp_path / 'store/reviews').exists()
    key = records[0]['key']
    detail = client.get(f'/api/v1/traces/{key}', headers=AUTH).json
    assert 'fake-key' not in str(detail)
    row = {'key': key, 'version': detail['version'], 'root': f'{2:016x}', 'reference': 'answer'}
    response = client.post('/api/v1/traces/score', json={'records': [row]}, headers=AUTH)
    assert response.status_code == 200, response.data
    report = response.json['reports']['recorded_agent']
    assert {m['identity']['name']: m['score'] for m in report['metrics']} == {
        'tool_success': 1.0,
        'tool_coverage': 0.5,
        'exact_match': 1.0,
    }
    path = tmp_path / 'store/snapshots' / (response.json['snapshot'] + '.json')
    assert len(read_snapshot(path)[0].selected().nodes) == 3
    assert client.post('/v1/traces', json=batch(span(7, 2, 'TOOL', 2)), headers=AUTH).status_code == 200
    assert client.post('/api/v1/traces/score', json={'records': [row]}, headers=AUTH).status_code == 409
    assert len(read_snapshot(path)[0].selected().nodes) == 3
    path.write_text(path.read_text() + ' ')
    with pytest.raises(ValueError, match='digest'):
        read_snapshot(path)


def test_reject_and_rollback(client: FlaskClient) -> None:
    for payload in (
        [],
        {'resourceLogs': []},
        batch(span(0, 0, 'AGENT')),
        batch(span(1, 0, 'AGENT'), span(1, 0, 'TOOL')),
    ):
        assert client.post('/v1/traces', json=payload, headers=AUTH).status_code == 400
    assert client.get('/api/v1/traces', headers=AUTH).json == {'records': []}
    assert client.post('/v1/traces', data='x', headers=AUTH).status_code == 415


def test_wire_formats(client: FlaskClient, tmp_path: Path) -> None:
    proto = pytest.importorskip('opentelemetry.proto.collector.trace.v1.trace_service_pb2')
    req = proto.ExportTraceServiceRequest()
    raw = req.resource_spans.add().scope_spans.add().spans.add()
    raw.trace_id = bytes.fromhex(TRACE)
    raw.span_id = bytes.fromhex('2' * 16)
    raw.name = 'agent'
    raw.attributes.add(key='gen_ai.operation.name').value.string_value = 'invoke_agent'
    path = tmp_path / 'data.pb'
    path.write_bytes(req.SerializeToString())
    res = client.post(
        '/v1/traces',
        data=gzip.compress(path.read_bytes()),
        content_type='application/x-protobuf',
        headers={**AUTH, 'Content-Encoding': 'gzip'},
    )
    assert res.status_code == 200 and res.data == b''
    expected = read_file(path)[0]
    assert TraceStore(tmp_path / 'store').read(expected.key) == expected
    assert expected.nodes[0].kind == 'agent'


def test_source_and_scope(tmp_path: Path) -> None:
    data = batch(
        span(1, 0, 'AGENT'),
        span(2, 1, 'AGENT'),
        span(3, 1, 'LLM', **{'gen_ai.usage.input_tokens': 1000, 'gen_ai.usage.output_tokens': 200}),
    )
    path = tmp_path / 'collector.jsonl'
    path.write_text(json.dumps(data) + '\n' + json.dumps(data))
    store = TraceStore(tmp_path)
    keys = store.put(read_file(path, 'attempt1'))
    assert len(keys) == 1
    record = store.read(keys[0])
    assert facts(record.select())['historical_tokens'] == 1200
    assert facts(record.select(f'{2:016x}'))['historical_tokens'] is None
    other = record.model_copy(update={'source': 'bridge'})
    item = Evidence(record=record, version=record.version, usage_record=other)
    assert read_snapshot(snapshot([item], tmp_path))[0].usage_record.source == 'bridge'
    with pytest.raises(ValueError, match='known task'):
        snapshot([item.model_copy(update={'root': f'{2:016x}'})], tmp_path)
    with pytest.raises(ValueError, match='known task'):
        snapshot([item.model_copy(update={'usage_record': other.model_copy(update={'attempt': 'attempt2'})})], tmp_path)
    with pytest.raises(ValueError):
        otlp(batch(span(1, 2, 'AGENT'), span(2, 1, 'AGENT')))[0].select()


def test_terminal_preview(client: FlaskClient) -> None:
    data = {
        'model': 'qwen3.8-flash',
        'api_url': 'https://model.example/v1',
        'api_key': 'model-secret',
        'datasets': ['terminal_bench_v2'],
        'agent_config': 'codex',
        'sandbox': {'enabled': True, 'engine': 'e2b', 'manager_config': {'api_key': 'control-secret'}},
    }
    result = client.post('/api/v1/eval/preview', json=data)
    assert result.status_code == 200, result.data
    assert result.json['settings']['terminal_bench_v2.environment_type'] == 'e2b'
    assert 'secret' not in result.text


def test_atif_import(tmp_path: Path) -> None:
    path = tmp_path / 'trajectory.json'
    path.write_text(
        json.dumps(
            {
                'schema_version': 'ATIF-v1.8',
                'agent': {'name': 'root'},
                'steps': [
                    {'source': 'user', 'message': 'question'},
                    {
                        'source': 'agent',
                        'message': 'intermediate',
                        'tool_calls': [{'function_name': 'shell', 'tool_call_id': 'one'}],
                    },
                ],
                'final_metrics': {'total_prompt_tokens': 1000, 'total_completion_tokens': 200},
                'subagent_trajectories': [{'agent': {'name': 'child'}, 'steps': []}],
            }
        )
    )
    record = read_file(path)[0]
    assert facts(record.select())['historical_tokens'] == 1200
    assert facts(record.select())['known_tools'] == 0
    assert facts(record.select('root/a0'))['historical_tokens'] is None
    path.write_text('{"steps":[')
    with pytest.raises(ValueError):
        read_file(path)


def test_atif_projection_preserves_system_role_and_event_links(tmp_path: Path) -> None:
    from evalscope.report.data_frames import serialize_messages
    from evalscope.trace.atif import project_atif, read_atif

    path = tmp_path / 'trajectory.json'
    path.write_text(
        json.dumps(
            {
                'schema_version': 'ATIF-v1.8',
                'agent': {'name': 'demo', 'version': '1.0.0'},
                'steps': [
                    {'step_id': 1, 'source': 'system', 'message': 'Reply concisely.'},
                    {'step_id': 2, 'source': 'user', 'message': 'What is 6 times 7?'},
                    {'step_id': 3, 'source': 'agent', 'message': '42'},
                ],
            }
        )
    )

    trace, messages = project_atif(read_atif(path)[0].select())

    assert [message.role for message in messages] == ['system', 'user', 'assistant']
    serialized = serialize_messages(messages)
    assert [(message['role'], message['content']) for message in serialized] == [
        ('system', 'Reply concisely.'),
        ('user', 'What is 6 times 7?'),
        ('assistant', '42'),
    ]
    events = trace.model_dump(mode='json')['events']
    assert [event['message_id'] for event in events] == [message['id'] for message in serialized]
    assert [event['step'] for event in events] == [1, 2, 3]


def test_only_local_trial_reads_verified_sibling_agent(tmp_path: Path) -> None:
    from evalscope.trace.atif import read_atif

    path = tmp_path / 'trajectory.json'
    refs = [
        {'session_id': 'child', 'trajectory_path': 'trajectory.child.json'},
        {'session_id': 'other', 'trajectory_path': 'trajectory.child.json'},
        {'session_id': 'child', 'trajectory_path': '../trajectory.child.json'},
    ]
    path.write_text(
        json.dumps({'steps': [{'source': 'agent', 'observation': {'results': [{'subagent_trajectory_ref': refs}]}}]})
    )
    path.with_name('trajectory.child.json').write_text(
        json.dumps({'session_id': 'child', 'steps': [], 'agent': {'name': 'worker'}})
    )
    assert len(read_atif(path)[0].nodes) == 2
    assert read_atif(path, trial=True)[0].select('root/a0').nodes[0].name == 'worker'


def test_otlp_timeline_keeps_raw_version_and_links_messages(client: FlaskClient) -> None:
    data = batch(
        span(1, 0, 'AGENT'),
        span(2, 1, 'LLM', **{'output.value': 'checking'}),
        span(3, 1, 'TOOL', 1, **{'input.value': 'pwd', 'output.value': '/app'}),
    )
    assert client.post('/v1/traces', json=data, headers=AUTH).status_code == 200
    key = client.get('/api/v1/traces', headers=AUTH).json['records'][0]['key']
    url = f'/api/v1/traces/{key}'
    raw = client.get(url, headers=AUTH).json
    detail = client.get(url + '?timeline=1', headers=AUTH).json
    assert detail['version'] == raw['version'] and detail['nodes'] == raw['nodes']
    reply, call, result = detail['messages']
    assert reply['content'] == 'checking'
    assert result['content'] == '/app'
    assert result['tool_call_id'] == call['tool_calls'][0]['id']
    assert [event['message_id'] for event in detail['agent_trace']['events']] == [reply['id'], call['id'], result['id']]


@pytest.mark.parametrize(
    ('index', 'answer', 'tool_output'),
    [(0, 'The weather in Paris is rainy.', 'rainy'), (1, 'The capital of France is Paris.', 'Paris')],
)
def test_genai_transcript(client: FlaskClient, index: int, answer: str, tool_output: str) -> None:
    path = Path(__file__).parents[1] / 'agent' / 'fixtures' / 'otel' / f'{index}.otlp.json'
    assert client.post('/v1/traces', json=json.loads(path.read_text()), headers=AUTH).status_code == 200
    key = client.get('/api/v1/traces', headers=AUTH).json['records'][0]['key']
    url = f'/api/v1/traces/{key}'
    raw = client.get(url, headers=AUTH).json
    detail = client.get(url + '?timeline=1', headers=AUTH).json
    assert detail['nodes'] == raw['nodes']
    call, result, reply = detail['messages']
    assert reply['content'] == answer and result['content'] == tool_output
    assert result['tool_call_id'] == call['tool_calls'][0]['id']
    assert call['tool_calls'][0]['arguments']
    assert [e['type'] for e in detail['agent_trace']['events']] == [
        'model_generate',
        'tool_call',
        'tool_result',
        'model_generate',
    ]
    row = {'key': key, 'version': detail['version'], 'reference': answer}
    report = client.post('/api/v1/traces/score', json={'records': [row]}, headers=AUTH).json['reports'][
        'recorded_agent'
    ]
    assert {m['identity']['name']: m['score'] for m in report['metrics']}['exact_match'] == 1.0


@pytest.mark.parametrize(
    ('value', 'reference'),
    [
        ('{"result":42}', '{"result":42}'),
        ('[1,2,3]', '[1,2,3]'),
        ('[{"role":"assistant","content":"42"}]', '42'),
        (None, '42'),
    ],
)
def test_openinference_answer(client: FlaskClient, value: str | None, reference: str) -> None:
    attrs = {'output.value': value} if value is not None else {}
    data = batch(span(1, 0, 'AGENT', **attrs))
    assert client.post('/v1/traces', json=data, headers=AUTH).status_code == 200
    key = client.get('/api/v1/traces', headers=AUTH).json['records'][0]['key']
    version = client.get(f'/api/v1/traces/{key}', headers=AUTH).json['version']
    row = {'key': key, 'version': version, 'reference': reference}
    report = client.post('/api/v1/traces/score', json={'records': [row]}, headers=AUTH).json['reports'][
        'recorded_agent'
    ]
    assert {m['identity']['name']: m['score'] for m in report['metrics']} == ({'exact_match': 1.0} if value else {})


def test_atif_trial_and_replay_keep_numeric_order_and_shared_observation(tmp_path: Path) -> None:
    from evalscope.agent.harbor.runtime import load_harbor_trace
    from evalscope.trace.convert import timeline

    path = tmp_path / 'agent' / 'trajectory.json'
    path.parent.mkdir()
    steps = [{'source': 'agent', 'message': str(i), 'step_id': i} for i in range(13)]
    steps[-1].update(
        tool_calls=[{'function_name': 'shell', 'tool_call_id': uid} for uid in ('a', 'b')],
        observation={'results': [{'content': 'combined'}]},
    )
    path.write_text(
        json.dumps(
            {
                'agent': {'name': 'parent'},
                'steps': steps,
                'subagent_trajectories': [{'agent': {'name': 'child'}, 'steps': steps}],
            }
        )
    )
    store = TraceStore(tmp_path)
    (key,) = store.put(read_file(path))
    record = store.read(key)
    live = load_harbor_trace('docker', {'trial_uri': tmp_path.as_uri()})
    for trace, messages in (live, timeline(record)):
        assert [m.content for m in messages if m.role == 'assistant'] == [str(i) for i in range(13)] * 2
        assert messages[-1].tool_call_id == messages[-2].tool_calls[-1].id
        assert messages[-1].content == 'combined' and trace.events[-1].payload['shared']
    assert [m.content for m in timeline(record.select('root/a0'))[1]][:13] == [str(i) for i in range(13)]


def test_atif_reused_call_id_is_scoped_to_the_original_turn(tmp_path: Path) -> None:
    from evalscope.trace.convert import timeline

    path = tmp_path / 'trajectory.json'
    steps = [
        {
            'source': 'agent',
            'tool_calls': [{'tool_call_id': 'call_0', 'function_name': 'shell'}],
            'observation': {'results': [{'source_call_id': 'call_0', 'content': result}]},
        }
        for result in ('first', 'second')
    ]
    path.write_text(json.dumps({'steps': steps}))
    _, messages = timeline(read_file(path)[0])
    results = {m.tool_call_id: m.content for m in messages if m.role == 'tool'}
    assert [results[m.tool_calls[0].id] for m in messages if m.role == 'assistant'] == ['first', 'second']


@pytest.mark.parametrize('parent,expected', [(1, 30), (2, None), (3, None)])
def test_nested_model_usage(parent: int, expected: int | None) -> None:
    usage = {'gen_ai.usage.input_tokens': 12, 'gen_ai.usage.output_tokens': 3}
    data = batch(span(1, 0, 'AGENT'), span(2, 1, 'LLM', **usage), span(3, 2, 'CHAIN'), span(4, parent, 'LLM', **usage))
    record, = otlp(data)
    assert facts(record.select())['historical_tokens'] == expected
