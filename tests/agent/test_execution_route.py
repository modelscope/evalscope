"""Execution contracts for independent workspaces and borrowed Harbor trials."""

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from evalscope import TaskConfig
from evalscope.agent.external.adapter import run_external_agent
from evalscope.agent.external.bridge.server import ModelProxyServer
from evalscope.agent.external.routing import direct_endpoint, resolve_route
from evalscope.agent.external.runners import AgentRunResult
from evalscope.agent.external.runners.evidence import claude_result, codex_events
from evalscope.agent.harbor.config import worker_environment
from evalscope.api.agent import ExecResult
from evalscope.api.dataset import Sample
from evalscope.api.registry import get_runner

BASE = dict(model='qwen3.8-flash', api_url='https://model.example/v1', api_key='fake-task-key')
E2B = dict(enabled=True, engine='e2b', manager_config={'api_key': 'fake-management-key'})


@pytest.mark.parametrize(
    'framework,protocol,url',
    [
        ('codex', 'openai_responses_api', 'https://model.example/v1'),
        ('deepseek-harness', 'openai_api', 'https://model.example/v1'),
        ('claude-code', 'anthropic_api', 'https://model.example'),
    ],
)
def test_direct_no_bridge(monkeypatch: pytest.MonkeyPatch, framework: str, protocol: str, url: str) -> None:
    task = TaskConfig(**BASE, datasets=['gsm8k'], agent_config=framework, sandbox=E2B)
    route = resolve_route(task)
    assert (route.route, route.engine, route.protocol) == ('direct', 'e2b', protocol)
    endpoint = direct_endpoint(task)
    assert endpoint.base_url == url and endpoint.direct
    assert 'fake-' not in str(endpoint) + endpoint.model_dump_json() + route.model_dump_json() + str(task)
    env = SimpleNamespace(name='enclave', engine='e2b', prepare=AsyncMock(), close=AsyncMock())
    proxy = AsyncMock(side_effect=AssertionError('Unexpected proxy'))
    monkeypatch.setattr(ModelProxyServer, 'get_or_start', proxy)
    runner = get_runner(framework)
    setup = AsyncMock()
    monkeypatch.setattr(runner, 'setup', setup)
    run = AsyncMock(return_value=AgentRunResult(output='debug', final_answer='answer'))
    monkeypatch.setattr(runner, 'run', run)
    result = run_external_agent(
        task_config=task,
        config=task.agent_config,
        model=object(),
        sample=Sample(id=1, input='question'),
        instruction_override='question',
        environment_override=env,
    )
    assert result.output.completion == 'answer' and result.trace.strategy == 'direct'
    assert run.await_args.kwargs['bridge'].trial_token == 'fake-task-key'
    setup.assert_awaited_once()
    env.close.assert_awaited_once()
    proxy.assert_not_called()


def test_explicit_key_and_protocol(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv('EVALSCOPE_BRIDGE_PUBLIC_URL', raising=False)
    args = dict(**BASE, datasets=['terminal_bench_v2'], sandbox=E2B, agent_config='codex')
    task = TaskConfig(**args)
    assert worker_environment(task)['E2B_API_KEY'] == 'fake-management-key'
    assert resolve_route(task, harbor=True).route == 'direct'
    with pytest.raises(ValueError, match='reachable Bridge'):
        TaskConfig(**args, eval_type='openai_api')
    with pytest.raises(ValueError, match='reachable Bridge'):
        TaskConfig(**{**args, 'agent_config': {'framework': 'codex', 'route': 'bridge'}})
    with pytest.raises(ValueError, match='loopback'):
        TaskConfig(**{**args, 'api_url': 'http://localhost:8000'})
    native = TaskConfig(**{**args, 'agent_config': 'harbor:codex'})
    assert worker_environment(native)['OPENAI_API_KEY'] == 'fake-task-key'
    assert resolve_route(native, harbor=True).route == 'harbor'
    monkeypatch.setenv('EVALSCOPE_BRIDGE_PUBLIC_URL', 'https://gateway.example')
    monkeypatch.setenv('EVALSCOPE_BRIDGE_PORT', '9123')
    assert resolve_route(TaskConfig(**args, eval_type='openai_api'), harbor=True).route == 'bridge'
    assert resolve_route(TaskConfig(**args), harbor=True).route == 'direct'


def test_borrowed_workspace(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    pytest.importorskip('harbor')
    from evalscope.agent.harbor.runner import EvalScopeAgent

    task = TaskConfig(**BASE, datasets=['terminal_bench_v2'], sandbox=E2B, agent_config='codex')
    runner = get_runner('codex')
    setup = AsyncMock()
    monkeypatch.setattr(runner, 'setup', setup)
    monkeypatch.setattr(runner, 'run', AsyncMock(return_value=AgentRunResult(output='final')))
    env = SimpleNamespace(
        exec=AsyncMock(return_value=SimpleNamespace(stdout='done', stderr='', return_code=0)), stop=AsyncMock()
    )
    agent = EvalScopeAgent(logs_dir=tmp_path, model_name=task.model)
    agent.bind(task, object(), Sample(id=2, input='question'), 'e2b')

    async def simulate() -> None:
        await agent.setup(env)
        assert isinstance(await agent.workspace.exec(['echo', 'a b']), ExecResult)
        await agent.run('question', env, SimpleNamespace())

    asyncio.run(simulate())
    assert agent.evidence.output.completion == 'final'
    assert env.exec.await_args.kwargs['command'] == "echo 'a b'"
    setup.assert_awaited_once()
    env.stop.assert_not_called()


def test_cli_evidence() -> None:
    events = codex_events(
        '\n'.join(
            [
                'invalid',
                json.dumps(
                    {
                        'type': 'item.completed',
                        'item': {'id': 't', 'type': 'command_execution', 'command': 'do not persist', 'exit_code': 1},
                    }
                ),
                json.dumps({'type': 'turn.completed', 'usage': {'input_tokens': 5, 'output_tokens': 2}}),
            ]
        )
    )
    assert events[0].payload['error'] and 'do not persist' not in str(events)
    assert events[1].token_usage == {'input': 5, 'output': 2}
    assert claude_result('{"type":"result","result":"ok"}')[0] == 'ok'
    with pytest.raises(RuntimeError):
        claude_result('{"type":"result","is_error":true,"result":"error"}')


def test_record_direct_in_evaluator(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from evalscope import run_task
    from evalscope.agent.environments.enclave import EnclaveAgentEnvironment
    from evalscope.trace import TraceStore
    from evalscope.trace.evaluation import facts

    directory = tmp_path / 'evidence'
    monkeypatch.setenv('EVALSCOPE_TRACE_DIR', str(directory))
    monkeypatch.setattr(EnclaveAgentEnvironment, 'prepare', AsyncMock())
    monkeypatch.setattr(EnclaveAgentEnvironment, 'close', AsyncMock())
    runner = get_runner('codex')
    monkeypatch.setattr(runner, 'setup', AsyncMock())
    events = codex_events('{"type":"turn.completed","usage":{"input_tokens":10,"output_tokens":3}}')
    monkeypatch.setattr(
        runner, 'run', AsyncMock(return_value=AgentRunResult(output='B', final_answer='B', events=events))
    )
    task = TaskConfig(
        **BASE,
        datasets=['general_mcq'],
        dataset_args={
            'general_mcq': {
                'local_path': str(Path(__file__).parents[2] / 'custom_eval/text/mcq'),
                'subset_list': ['example'],
            }
        },
        agent_config='codex',
        sandbox=E2B,
        limit=1,
        eval_batch_size=1,
        work_dir=str(tmp_path),
        analysis_report=False,
    )
    report = run_task(task)['general_mcq']
    assert report.primary_metric.score == 1.0
    store = TraceStore(directory)
    (row,) = store.records()
    assert row['source'] == 'cli'
    record = store.read(row['key']).select()
    assert record.nodes[0].data['attributes']['output.value'] == 'B'
    assert facts(record)['historical_tokens'] == 13
    assert not any(b'fake-task-key' in file.read_bytes() for file in tmp_path.rglob('*') if file.is_file())


def test_scoped_probe_expires() -> None:
    from aiohttp import ClientSession

    async def invoke() -> None:
        proxy = await ModelProxyServer.get_or_start(host='127.0.0.1', port=None)
        try:
            async with ClientSession() as client:
                async with proxy.trial_session(model=SimpleNamespace(name='fake'), framework='codex') as session:
                    url = session.base_url + '/trial-ready'
                    headers = {'Authorization': 'Bearer ' + session.token}
                    async with client.get(url) as res:
                        assert res.status == 401
                    async with client.get(url, headers=headers) as res:
                        assert res.status == 200 and await res.text() == 'evalscope-trial-ready'
                async with client.get(url, headers=headers) as res:
                    assert res.status == 401
                for path in ('/openai/v1/responses', '/anthropic/v1/messages'):
                    async with client.post(session.base_url + path, headers=headers, json={}) as res:
                        assert res.status == 401
                        assert session.token.removeprefix('trial-') not in await res.text()
        finally:
            await proxy.shutdown()

    asyncio.run(invoke())


def test_dashscope_protocol_selection_and_legacy_local() -> None:

    config = dict(**BASE, datasets=['terminal_bench_v2'], sandbox=E2B)
    config['api_url'] = 'https://dashscope.aliyuncs.com/compatible-mode/v1'
    for name in ('codex', 'dsh', 'claude-code'):
        task = TaskConfig(**config, agent_config=name)
        expected = 'https://dashscope.aliyuncs.com/apps/anthropic' if name == 'claude-code' else config['api_url']
        assert direct_endpoint(task).base_url == expected
        if name == 'dsh':
            assert task.agent_config.framework == 'deepseek-harness'

    legacy = TaskConfig(
        **BASE,
        datasets=['general_mcq'],
        agent_config={'mode': 'external', 'framework': 'mock', 'environment': 'local'},
        sandbox={'enabled': True, 'engine': 'docker'},
    )
    assert resolve_route(legacy).engine == 'local'
    assert resolve_route(legacy).route == 'bridge'


def test_preflight_rejects_silent_bypass_before_inference(tmp_path: Path) -> None:
    from evalscope import run_task
    from evalscope.service.blueprints.eval import _resolve_benchmarks

    for name in ('multi_if', 'scicode_verified', 'ref_adv_s', 'scicode'):
        assert 'external' not in _resolve_benchmarks([name]).benchmarks[name].modes
    task = TaskConfig(
        **BASE,
        datasets=['multi_if'],
        work_dir=str(tmp_path),
        agent_config={'mode': 'external', 'framework': 'mock', 'environment': 'local'},
    )
    with pytest.raises(ValueError, match='does not support external harness'):
        run_task(task)
    gaia = TaskConfig(**BASE, datasets=['gaia'], work_dir=str(tmp_path), agent_config='codex', sandbox=E2B)
    with pytest.raises(ValueError, match='gaia does not support e2b'):
        run_task(gaia)


def test_trace_failure_survives_inference_exception(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from unittest.mock import Mock

    from evalscope.evaluator.evaluator import DefaultEvaluator
    from evalscope.trace import TraceStore

    monkeypatch.setenv('EVALSCOPE_TRACE_DIR', str(tmp_path))
    task = TaskConfig(**BASE, datasets=['gsm8k'], agent_config='codex', sandbox=E2B)
    benchmark = SimpleNamespace(name='gsm8k', run_inference=Mock(side_effect=TimeoutError('sensitive detail')))
    evaluator = SimpleNamespace(benchmark=benchmark, task_config=task, model=object())
    with pytest.raises(TimeoutError):
        DefaultEvaluator._predict_sample(evaluator, Sample(input='test', id=1), str(tmp_path))
    store = TraceStore(tmp_path)
    (row,) = store.records()
    record = store.read(row['key']).select()
    assert [n.kind for n in record.nodes] == ['agent', 'run_start', 'error', 'run_end']
    assert row['execution']['error'] == 'TimeoutError'
    assert 'sensitive detail' not in record.model_dump_json()


def test_native_streams_and_aggregate_usage() -> None:
    from evalscope.agent.external.runners.evidence import dsh_events
    from evalscope.api.agent import AgentTrace
    from evalscope.trace.convert import native
    from evalscope.trace.evaluation import facts

    rows = [
        {
            'type': 'assistant',
            'message': {
                'id': 'm',
                'content': [{'type': 'tool_use', 'id': 'a', 'name': 'Bash', 'input': {'command': 'pwd'}}],
            },
        },
        {'type': 'assistant', 'message': {'id': 'm', 'content': []}},
        {'type': 'user', 'message': {'content': [{'type': 'tool_result', 'tool_use_id': 'a', 'is_error': True}]}},
        {'type': 'result', 'result': 'done', 'usage': {'input_tokens': 11, 'output_tokens': 7}},
    ]
    _, events = claude_result('\n'.join(map(json.dumps, rows)))
    assert [e.type.value for e in events] == ['model_generate', 'tool_call', 'tool_result', 'env_exec']
    stats = facts(native(AgentTrace(events=events), 'attempt', 'cli'))
    assert (stats['successful_tools'], stats['known_tools'], stats['historical_tokens']) == (0, 1, 18)
    events = dsh_events('{"type":"tool/call","id":"a","name":"bash"}\n{"type":"tool/result","id":"a","is_error":false}')
    assert facts(native(AgentTrace(events=events), 'attempt', 'cli'))['successful_tools'] == 1


def test_chat_tool_text_has_no_structured_outcome() -> None:
    from evalscope.agent.external.bridge.trace_recorder import BridgeTraceRecorder
    from evalscope.api.model import ModelOutput
    from evalscope.trace.convert import native
    from evalscope.trace.evaluation import facts

    recorder = BridgeTraceRecorder(trial_id='test', framework='mock')
    output = ModelOutput.from_content(model='mock', content='ok')
    recorder.record_openai_turn({'messages': [{'role': 'user', 'content': 'test'}]}, output)
    recorder.record_openai_turn(
        {'messages': [{'role': 'tool', 'tool_call_id': 'a', 'content': 'ERROR: lookup failed'}]}, output
    )
    stats = facts(native(recorder.snapshot(), 'attempt', 'bridge'))
    assert (stats['tool_calls'], stats['known_tools'], stats['successful_tools']) == (1, 0, 0)


def test_cli_trace_redacts_shell_credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    task = TaskConfig(**BASE, datasets=['gsm8k'], agent_config='codex', sandbox=E2B)
    env = SimpleNamespace(name='e2b', prepare=AsyncMock(), close=AsyncMock())
    runner = get_runner('codex')
    monkeypatch.setattr(runner, 'setup', AsyncMock())
    events = codex_events(
        json.dumps(
            {'type': 'item.started', 'item': {'type': 'command_execution', 'id': 'x', 'command': 'echo fake-task-key'}}
        )
    )
    events += codex_events(
        json.dumps(
            {
                'type': 'item.completed',
                'item': {
                    'type': 'command_execution',
                    'id': 'x',
                    'aggregated_output': 'fake-task-key TEST_API_KEY="demo secret"',
                    'exit_code': 0,
                },
            }
        )
    )
    monkeypatch.setattr(runner, 'run', AsyncMock(return_value=AgentRunResult(output='answer', events=events)))
    result = run_external_agent(
        task_config=task,
        config=task.agent_config,
        model=object(),
        sample=Sample(id=0, input='question'),
        instruction_override='question',
        environment_override=env,
    )
    assert 'fake-task-key' not in result.trace.model_dump_json()
    assert result.trace.events[1].payload['command'] == 'echo [REDACTED]'
    assert result.trace.events[2].payload['output'] == '[REDACTED] TEST_API_KEY=[REDACTED]'


def test_dsh_session_command_preview(tmp_path: Path) -> None:
    """The session stores raw JSON arguments. Keep the call even if its arguments are malformed."""
    import shutil
    import subprocess

    from evalscope.agent.external.runners.deepseek_harness import _SESSION_READER
    from evalscope.agent.external.runners.evidence import dsh_events

    node = shutil.which('node')
    if not node:
        pytest.skip('The DSH session reader runs on Node.js.')
    sessions = tmp_path / 'sessions'
    sessions.mkdir()
    rows = [
        {'type': 'tool/call', 'data': {'name': 'bash', 'callId': str(i), 'arguments': args}}
        for i, args in enumerate(['{"command":"git status","other":"private"}', '{', {'command': 'pwd'}])
    ]
    rows.append(
        {
            'type': 'tool/call',
            'data': {'name': 'read', 'callId': 'f', 'arguments': {'path': '/file', 'other': 'private'}},
        }
    )
    rows.append(
        {
            'type': 'tool/result',
            'data': {
                'message': {
                    'source': {'callId': 'f'},
                    'content': [{'isError': False, 'content': [{'type': 'text', 'text': 'found'}], 'other': 'private'}],
                }
            },
        }
    )
    rows.append(
        {
            'type': 'assistant/message',
            'data': {
                'message': {
                    'content': [{'type': 'text', 'text': 'found the file'}, {'type': 'thinking', 'text': 'private'}]
                }
            },
        }
    )
    (sessions / 'session.jsonl').write_text('\n'.join(map(json.dumps, rows)))
    output = subprocess.check_output([node, '-e', _SESSION_READER, str(tmp_path)], text=True)
    assert 'private' not in output
    events = dsh_events(output)
    assert [event.payload.get('command') for event in events[:3]] == ['git status', None, 'pwd']
    assert events[-1].payload['text'] == 'found the file'
    assert events[3].payload['arguments'] == {'path': '/file'}
    assert events[4].payload['output'] == 'found' and events[4].payload['error'] is False


def test_shortcuts_update_and_legacy_route(monkeypatch: pytest.MonkeyPatch) -> None:
    from evalscope.arguments import parse_args

    monkeypatch.setattr('sys.argv', ['eval', '--sandbox', 'docker', '--agent-config', 'codex'])
    cli = parse_args()
    task = TaskConfig(**BASE, datasets=['gsm8k'], sandbox=cli.sandbox, agent_config=cli.agent_config)
    assert task.execution_route('gsm8k').protocol == 'openai_responses_api'
    assert not task.judge.models
    assert BASE['api_key'] not in str(task.to_dict())
    task.update({'agent_config': {'framework': 'claude-code', 'kwargs': {'extra_args': ['--verbose']}}})
    assert task.execution_route('gsm8k').protocol == 'anthropic_api'
    task.update({'agent_config': 'dsh'})
    assert task.agent_config.kwargs == {}
    assert task.execution_route('gsm8k').protocol == 'openai_api'
    task.update({'agent_config': {'mode': 'external', 'framework': 'codex', 'environment': 'local'}})
    route = task.execution_route('gsm8k')
    assert (route.route, route.engine) == ('bridge', 'local')
    task.update({'model': 'new-model', 'agent_config': {'framework': 'dsh'}})
    assert task.model_id == task.resolve_judge().models[0].model_id == 'new-model'
    assert task.execution_route('gsm8k').route == 'bridge'
    assert task.agent_config.environment == 'local'


def test_reject_model_or_connection_mismatch() -> None:
    with pytest.raises(ValueError, match='model_name'):
        TaskConfig(
            **BASE,
            datasets=['gsm8k'],
            sandbox='docker',
            agent_config={'framework': 'codex', 'kwargs': {'model_name': 'other'}},
        )
    agent = {'framework': 'codex', 'environment_extra': {'manager_config': {'api_key': 'old-key'}}}
    with pytest.raises(ValueError, match='manager_config'):
        TaskConfig(**BASE, datasets=['gsm8k'], sandbox=E2B, agent_config=agent)
    agent['environment_extra']['manager_config'] = E2B['manager_config']
    task = TaskConfig(**BASE, datasets=['gsm8k'], sandbox=E2B, agent_config=agent)
    assert 'fake-management-key' not in str(task.to_dict())


@pytest.mark.parametrize('name', ['mmmu', 'mcp_atlas', 'gaia'])
def test_block_unsupported_workspace_or_inputs(name: str) -> None:
    task = TaskConfig(**BASE, datasets=[name], sandbox=E2B, agent_config='codex')
    with pytest.raises(ValueError, match='does not support'):
        task.execution_route(name)


@pytest.mark.parametrize('actual', ['local', 'unidentified-wrapper'])
def test_borrowed_workspace_must_confirm_engine(actual: str) -> None:
    task = TaskConfig(**BASE, datasets=['officeqa'], agent_config='codex')
    assert task.execution_route('officeqa').engine == 'docker'
    env = SimpleNamespace(name=actual, prepare=AsyncMock(), close=AsyncMock())
    with pytest.raises(ValueError, match='Requested workspace'):
        run_external_agent(
            task_config=task,
            config=task.agent_config,
            model=object(),
            benchmark='officeqa',
            sample=Sample(id=1, input='question'),
            environment_override=env,
        )
    env.prepare.assert_not_called()
    env.close.assert_awaited_once()


def test_gaia_mounts_only_current_attachment(tmp_path: Path) -> None:
    from evalscope.api.registry import get_benchmark

    task = TaskConfig(**BASE, datasets=['gaia'], agent_config='dsh', sandbox={'engine': 'docker'})
    adapter = get_benchmark('gaia', task)
    adapter._host_files_dir = str(tmp_path)
    for name in ['question.txt', 'other.txt', 'metadata.parquet']:
        (tmp_path / name).write_text(name)
    (tmp_path / 'link.txt').symlink_to(tmp_path / 'metadata.parquet')

    def build(filename: str) -> dict:
        env = adapter.build_environment(Sample(input='question', metadata={'file_name': filename}))
        return env._sandbox_config_dict.get('volumes', {})

    assert build('question.txt') == {
        str(tmp_path / 'question.txt'): {'bind': '/shared_files/question.txt', 'mode': 'ro'}
    }
    assert not build('')
    for name in ['metadata.parquet', '../question.txt', 'link.txt']:
        with pytest.raises(ValueError, match='attachment'):
            build(name)


def test_partial_tool_calls_and_store_failure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from unittest.mock import Mock

    from evalscope.api.agent.trace import AgentTrace, EventType
    from evalscope.evaluator.evaluator import DefaultEvaluator
    from evalscope.trace import TraceStore
    from evalscope.trace.convert import capture_failure, native
    from evalscope.trace.evaluation import facts

    trace = AgentTrace(framework='codex', strategy='direct')
    for i, (kind, uid) in enumerate(
        [('tool_result', 'a'), ('tool_call', 'a'), ('tool_result', 'a'), ('tool_call', 'b')]
    ):
        trace.add_event(step=i, type=EventType(kind), payload={'id': uid, 'name': 'bash', 'error': False})
    stats = facts(native(trace, 'test', 'cli').select())
    assert (stats['tool_calls'], stats['known_tools'], stats['successful_tools']) == (2, 1, 1)
    capture_failure(
        str(tmp_path),
        'gsm8k:1:test',
        'codex',
        'docker',
        'TimeoutError',
        'run',
        'execution',
        partial=tuple(trace.events),
    )
    store = TraceStore(tmp_path)
    (record,) = store.records()
    assert [n.kind for n in store.read(record['key']).select().nodes][-3:] == ['tool_call', 'error', 'run_end']
    bad = tmp_path / 'bad'
    bad.write_text('not a directory')
    monkeypatch.setenv('EVALSCOPE_TRACE_DIR', str(bad))
    state = SimpleNamespace(
        sample_id=1, agent_trace=trace, metadata={}, input_text='q', output=SimpleNamespace(completion='ok')
    )
    bench = SimpleNamespace(name='gsm8k', run_inference=Mock(return_value=state))
    evaluator = SimpleNamespace(benchmark=bench, task_config=SimpleNamespace(work_dir='demo'), model=object())
    assert DefaultEvaluator._predict_sample(evaluator, Sample(input='q', id=1), str(tmp_path)) is state
    bench.run_inference.assert_called_once()


@pytest.mark.parametrize('framework', ['codex', 'claude-code'])
def test_install_timeout_separate_from_execution(framework: str) -> None:
    env = SimpleNamespace(
        exec=AsyncMock(side_effect=[ExecResult(returncode=1), ExecResult(), ExecResult(returncode=137, timed_out=True)])
    )
    runner = get_runner(framework)(install_timeout_s=7)
    with pytest.raises(TimeoutError, match='installation timed out after 7'):
        asyncio.run(runner.setup(env))
    assert env.exec.await_args.kwargs['timeout'] == 7


def test_legacy_enclave_default_and_unregistered_environment() -> None:
    agent = {'mode': 'external', 'framework': 'codex', 'environment': 'enclave'}
    task = TaskConfig(**BASE, datasets=['gsm8k'], agent_config=agent)
    assert task.execution_route('gsm8k').engine == 'docker'
    task.update({'agent_config': {'environment': 'typo'}})
    with pytest.raises(ValueError, match='unknown external agent environment'):
        task.execution_route('gsm8k')


def test_tool_return_evidence() -> None:
    result = codex_events(
        json.dumps(
            {
                'type': 'item.completed',
                'item': {
                    'type': 'command_execution',
                    'id': 'x',
                    'stdout': '',
                    'stderr': 'denied',
                    'exit_code': 2,
                    'duration_ms': 25,
                },
            }
        )
    )[0]
    assert result.latency_ms == 25
    assert result.payload['stdout'] == '' and result.payload['stderr'] == 'denied'
    assert result.payload['error'] is True and result.payload['exit_code'] == 2
    result = codex_events(
        json.dumps(
            {
                'type': 'item.completed',
                'item': {'type': 'command_execution', 'id': 'y', 'aggregated_output': 'a' * 65537},
            }
        )
    )[0]
    assert result.payload['truncated'] and len(result.payload['output']) == 65536
    assert result.payload['error'] == 'unknown'
    content = [{'type': 'text', 'text': 'answer'}, {'type': 'image', 'data': 'private'}]
    block = {'type': 'tool_result', 'tool_use_id': 'x', 'is_error': False, 'content': content}
    _, events = claude_result(json.dumps({'type': 'user', 'message': {'content': [block]}}), partial=True)
    assert events[0].payload['output'] == 'answer' and 'private' not in str(events)


def test_legacy_sandbox_draft_and_shortcuts() -> None:
    draft = {'engine': 'docker'}
    assert TaskConfig(**BASE, sandbox=draft).sandbox.enabled
    legacy = {'mode': 'external', 'framework': 'codex', 'environment': 'local'}
    assert TaskConfig(**BASE, sandbox=draft, agent_config=legacy).sandbox.enabled
    for config in ('codex', {'framework': 'codex', 'timeout': 600}):
        task = TaskConfig(**BASE, datasets=['gsm8k'], agent_config=config, sandbox=draft)
        assert task.sandbox.enabled and task.execution_route('gsm8k').route == 'direct'
        assert task.execution_route('gsm8k').engine == 'docker'
        assert not TaskConfig(**BASE, agent_config=config, sandbox={**draft, 'enabled': False}).sandbox.enabled
    assert draft == {'engine': 'docker'}


def test_self_judge_does_not_change_scoring_policy() -> None:
    from evalscope.api.registry import get_benchmark

    for name in ('gsm8k', 'terminal_bench_v2', 'deepsearchqa'):
        task = TaskConfig(**BASE, datasets=[name])
        assert not task.judge.models
        adapter = get_benchmark(name, task)
        adapter.validate_judge_strategy()
        assert task.judge.strategy == 'auto' and not task.judge.models
        assert adapter.use_llm_judge == (name == 'deepsearchqa')


def test_atif_observations_match_by_id_before_position(tmp_path: Path) -> None:
    from evalscope.agent.harbor.runtime import load_harbor_trace

    (tmp_path / 'agent').mkdir()
    calls = [{'tool_call_id': uid, 'function_name': uid, 'arguments': {}} for uid in ('a', 'b')]
    results = [
        {'source_call_id': 'b', 'is_error': True, 'content': 'second'},
        {'source_call_id': 'a', 'content': 'first'},
    ]
    step = {'source': 'agent', 'step_id': 1, 'tool_calls': calls, 'observation': {'results': results}}
    (tmp_path / 'agent/trajectory.json').write_text(json.dumps({'steps': [step]}))
    trace, messages = load_harbor_trace('docker', {'trial_uri': tmp_path.as_uri()})
    assert [(m.tool_call_id, m.content) for m in messages if m.role == 'tool'] == [('b', 'second'), ('a', 'first')]
    assert [e.payload['error'] for e in trace.events if e.type == 'tool_result'] == [True, 'unknown']


def test_harbor_trial_uri_preserves_atif_during_capture(tmp_path: Path) -> None:
    from evalscope.agent.harbor.runtime import load_harbor_trace
    from evalscope.trace import TraceStore
    from evalscope.trace.convert import capture

    trial = tmp_path / '试验 1 # %20'
    (trial / 'agent').mkdir(parents=True)
    doc = {'session_id': 'original', 'steps': [{'source': 'agent', 'message': 'answer', 'step_id': 1}]}
    (trial / 'agent/trajectory.json').write_text(json.dumps(doc))
    result = {'trial_uri': trial.as_uri()}
    trace, messages = load_harbor_trace('docker', result)
    assert messages and messages[0].content == 'answer'

    state = SimpleNamespace(
        agent_trace=trace, messages=messages, output=None, input_text='question', metadata={'result': result}, sample_id=0
    )
    capture(state, str(tmp_path), 'test', harbor=True)
    record = TraceStore(tmp_path).read(state.metadata['trace_ref']['key'])
    assert record.source == 'atif-v1'
    assert record.nodes[0].data['header']['session_id'] == 'original'


def test_harbor_trial_host_is_not_a_local_directory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from evalscope.agent.harbor.runtime import load_harbor_trace

    monkeypatch.chdir(tmp_path)
    agent = tmp_path / 'host' / 'trial' / 'agent'
    agent.mkdir(parents=True)
    (agent / 'trajectory.json').write_text(json.dumps({'steps': []}))
    assert load_harbor_trace('docker', {'trial_uri': 'file://host/trial'}) == (None, None)


def test_stored_bridge_output_survives_without_report_messages(tmp_path: Path) -> None:
    from evalscope.api.agent.trace import AgentTrace, AgentTraceEvent, EventType
    from evalscope.api.messages import ChatMessageTool
    from evalscope.trace import TraceStore
    from evalscope.trace.convert import capture

    msg = ChatMessageTool(id='msg', content='value TEST_API_KEY=private', tool_call_id='call')
    event = AgentTraceEvent(
        type=EventType.TOOL_RESULT, step=1, message_id=msg.id, payload={'id': 'call', 'error': None}
    )
    state = SimpleNamespace(
        agent_trace=AgentTrace(strategy='bridge', events=[event]),
        messages=[msg],
        output=None,
        input_text='question',
        metadata={},
        sample_id=0,
    )
    capture(state, str(tmp_path), 'test', harbor=False)
    record = TraceStore(tmp_path).read(state.metadata['trace_ref']['key']).select()
    node = next(n for n in record.nodes if n.kind == 'tool')
    assert node.data['payload']['output'] == 'value TEST_API_KEY=[REDACTED]'
    assert node.success is None and 'output' not in event.payload


def test_cli_messages_keep_text_and_pair_calls_by_id() -> None:
    from evalscope.agent.external.runners.evidence import claude_result, codex_events
    from evalscope.api.agent.trace import AgentTrace, link_messages

    items = [
        {'type': 'reasoning', 'text': 'hidden'},
        {'type': 'agent_message', 'text': 'checking'},
    ]
    events = codex_events('\n'.join(json.dumps({'type': 'item.completed', 'item': item}) for item in items))
    assert [msg.content for msg in link_messages(AgentTrace(events=events))] == ['checking']

    rows = [
        {'type': 'assistant', 'message': {'id': 'm', 'content': [{'type': 'text', 'text': 'checking'}]}},
        {
            'type': 'assistant',
            'message': {
                'id': 'm',
                'content': [
                    {'type': 'tool_use', 'id': key, 'name': 'read', 'input': {'path': key}} for key in ['a', 'b']
                ],
            },
        },
        {
            'type': 'user',
            'message': {
                'content': [{'type': 'tool_result', 'tool_use_id': key, 'content': key.upper()} for key in ['b', 'a']]
            },
        },
    ]
    with pytest.raises(RuntimeError, match='successful final result') as failure:
        claude_result('\n'.join(map(json.dumps, rows)))
    events = failure.value.trace_events
    turn, second, first = link_messages(AgentTrace(events=events))
    assert turn.content == 'checking'
    assert [call.id for call in turn.tool_calls] == ['a', 'b']
    assert (second.tool_call_id, second.content, first.tool_call_id, first.content) == ('b', 'B', 'a', 'A')
    assert [e.message_id for e in events] == [turn.id] * 3 + [second.id, first.id]


@pytest.mark.parametrize('preview', [True, False])
def test_execution_respects_current_route(preview: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    task = TaskConfig(**BASE, datasets=['gsm8k'], agent_config='codex', sandbox='docker')
    if preview:
        assert task.execution_route('gsm8k').route == 'direct'
    task.update({'agent_config': {'route': 'bridge'}})
    runner = get_runner('codex')
    run = AsyncMock(return_value=AgentRunResult(output='done', final_answer='done'))
    monkeypatch.setattr(runner, 'setup', AsyncMock())
    monkeypatch.setattr(runner, 'run', run)
    result = run_external_agent(
        task_config=task,
        config=task.agent_config,
        model=object(),
        sample=Sample(id=1, input='test'),
        benchmark='gsm8k',
        environment_override=SimpleNamespace(name='docker'),
        close_environment=False,
        instruction_override='test',
    )
    assert result.trace.strategy == 'bridge'
    assert run.await_args.kwargs['bridge'].trial_token != BASE['api_key']


def test_forwarded_port_parallelism(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv('EVALSCOPE_BRIDGE_PUBLIC_URL', 'https://gateway.example')
    monkeypatch.setenv('EVALSCOPE_BRIDGE_PORT', '9123')
    args = dict(**BASE, datasets=['gsm8k'], agent_config={'framework': 'codex', 'route': 'bridge'})
    task = TaskConfig(**args, sandbox=E2B)
    assert task.eval_batch_size == task.generation_config.batch_size == 1
    with pytest.raises(ValueError, match='eval_batch_size=1'):
        TaskConfig(**args, sandbox=E2B, eval_batch_size=2)
    task.update({'agent_config': 'codex'})
    assert task.eval_batch_size == 1
    task.update({'agent_config': {'route': 'auto'}})
    assert task.eval_batch_size > 1
    assert TaskConfig(**args, sandbox='docker', eval_batch_size=2).eval_batch_size == 2
    legacy = TaskConfig(
        **{**args, 'datasets': ['terminal_bench_v2']},
        dataset_args={'terminal_bench_v2': {'extra_params': {'environment_type': 'e2b'}}},
    )
    assert legacy.eval_batch_size == 1


@pytest.mark.parametrize('agent', ['dsh', {'framework': 'dsh'}])
def test_partial_switch_preserves_bridge_route(agent: str | dict) -> None:
    task = TaskConfig(
        **BASE,
        datasets=['gsm8k'],
        sandbox='docker',
        agent_config={
            'framework': 'codex',
            'timeout': 601,
            'route': 'bridge',
            'kwargs': {'extra_args': ['--old-flag']},
        },
    )
    task.update({'agent_config': agent})
    assert task.execution_route('gsm8k').route == 'bridge'
    assert task.agent_config.timeout == 601 and not task.agent_config.kwargs


@pytest.mark.parametrize('engine', ['docker', 'local'])
def test_job_bench_actual_workspace(engine: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from evalscope.agent.environments.enclave import EnclaveAgentEnvironment
    from evalscope.agent.environments.local import TemporaryLocalAgentEnvironment
    from evalscope.api.registry import get_benchmark
    from evalscope.benchmarks.job_bench.utils import JobBenchArtifactEnvironment

    args = (
        dict(agent_config='codex', sandbox='docker')
        if engine == 'docker'
        else dict(agent_config={'mode': 'external', 'framework': 'codex', 'environment': 'local'})
    )
    task = TaskConfig(**BASE, datasets=['job_bench'], **args)
    bench = get_benchmark('job_bench', task)
    runner = get_runner('codex')
    run = AsyncMock(return_value=AgentRunResult(output='done', final_answer='done'))
    monkeypatch.setattr(runner, 'setup', AsyncMock())
    monkeypatch.setattr(runner, 'run', run)
    monkeypatch.setattr(JobBenchArtifactEnvironment, 'prepare', AsyncMock())
    sample = Sample(id=1, input='question', metadata={'artifact_dir': str(tmp_path)})
    result = bench._maybe_run_external_agent(task.agent_config, SimpleNamespace(name='mock'), sample)
    workspace = run.await_args.kwargs['env']
    assert workspace.engine == result.trace.environment == engine
    assert isinstance(workspace._env, EnclaveAgentEnvironment if engine == 'docker' else TemporaryLocalAgentEnvironment)


def test_job_bench_rejects_unavailable_workspace() -> None:
    task = TaskConfig(**BASE, datasets=['job_bench'], agent_config='dsh', sandbox=E2B)
    with pytest.raises(ValueError, match='job_bench does not support e2b'):
        task.execution_route('job_bench')


def test_auto_route_in_saved_benchmark_identity(tmp_path: Path) -> None:
    from evalscope.api.registry import get_benchmark
    from evalscope.evaluation_versioning import ComparisonIdentity, ResolvedBenchmarkSpec, build_benchmark_identity
    from evalscope.utils.io_utils import dict_to_yaml

    task = TaskConfig(**BASE, datasets=['gsm8k'], agent_config='dsh', sandbox='docker')
    spec = ResolvedBenchmarkSpec.from_adapter(get_benchmark('gsm8k', task), task)
    assert spec.resolved_route == 'direct'
    saved = []
    for route in ('bridge', 'direct'):
        current = spec.model_copy(update={'resolved_route': route})
        identity = build_benchmark_identity(current, 'v1.0', task)
        path = tmp_path / f'{route}.yaml'
        dict_to_yaml(
            {
                **task.to_dict(),
                'resolved_benchmarks': {'gsm8k': current.model_dump(mode='json')},
                'evaluation_identity': {'benchmarks': {'gsm8k': identity.model_dump()}},
            },
            str(path),
        )
        saved.append((identity.fingerprint, ComparisonIdentity.from_snapshot(path, 'gsm8k').settings))
    assert saved[0][0] != saved[1][0] and saved[0][1] != saved[1][1]


def test_job_bench_judge_ignores_links_outside_workspace(tmp_path: Path) -> None:
    from evalscope.benchmarks.job_bench.utils import collect_image_attachments, extract_all_file_contents

    output = tmp_path / 'output'
    output.mkdir()
    (output / 'answer.txt').write_text('answer')
    other = tmp_path / 'other.txt'
    other.write_text('outside')
    for name in ('link.txt', 'link.png'):
        (output / name).symlink_to(other)
    contents = extract_all_file_contents(output)
    assert 'answer' in contents and 'outside' not in contents
    assert not collect_image_attachments(output)


@pytest.mark.parametrize('framework', ['dsh', 'deepseek-harness'])
def test_reselecting_dsh_preserves_runner_settings(framework: str) -> None:
    task = TaskConfig(
        **BASE,
        datasets=['gsm8k'],
        sandbox='docker',
        agent_config={'framework': 'dsh', 'timeout': 601, 'kwargs': {'auto_install': False}},
    )
    task.update({'agent_config': {'mode': 'external', 'framework': framework, 'route': 'auto'}})
    assert task.agent_config.timeout == 601
    assert task.agent_config.kwargs == {'auto_install': False}


def test_rescore_preserves_prediction_agent() -> None:
    from evalscope.api.registry import get_benchmark
    from evalscope.evaluation_versioning import ResolvedBenchmarkSpec, validate_prediction_agent

    args = dict(**BASE, datasets=['gsm8k'], agent_config='dsh', sandbox='docker')
    task = TaskConfig(**args)
    spec = ResolvedBenchmarkSpec.from_adapter(get_benchmark('gsm8k', task), task)
    snapshot = {**task.to_dict(), 'resolved_benchmarks': {'gsm8k': spec.model_dump()}}
    for change in [{'agent_config': 'claude-code'}, {'api_key': None}, {'sandbox': E2B}, {'agent_config': None}]:
        other = TaskConfig(**{**args, **change})
        with pytest.raises(ValueError, match='without use_cache'):
            validate_prediction_agent(snapshot, spec, other)
    validate_prediction_agent(snapshot, spec, TaskConfig(**args, judge={'models': [{'model_id': 'reviewer'}]}))


def test_rescore_legacy_trial_agent() -> None:
    from evalscope.api.registry import BENCHMARK_REGISTRY
    from evalscope.evaluation_versioning import ResolvedBenchmarkSpec, validate_prediction_agent

    name = 'terminal_bench_v2'
    task = TaskConfig(**BASE, datasets=[name])
    spec = ResolvedBenchmarkSpec.from_meta(BENCHMARK_REGISTRY[name], task)
    snapshot = {**task.to_dict(), 'resolved_benchmarks': {name: spec.model_dump()}}
    validate_prediction_agent(snapshot, spec, task)
    validate_prediction_agent(snapshot, spec, TaskConfig(**BASE, datasets=[name], agent_config='terminus-2'))
    changed = spec.model_copy(update={'extra_params': {**spec.extra_params, 'agent_name': 'oracle'}})
    with pytest.raises(ValueError, match='Agent framework changed'):
        validate_prediction_agent(snapshot, changed, task)


@pytest.mark.parametrize('name', ['gsm8k', 'terminal_bench_v2'])
def test_partial_sandbox_update_keeps_target_and_drops_cross_engine_settings(name: str) -> None:
    task = TaskConfig(
        **BASE,
        datasets=[name],
        agent_config='codex',
        sandbox={
            **E2B,
            'manager_config': {**E2B['manager_config'], 'domain': 'example.org'},
            'default_config': {'template': 'mine'},
        },
    )
    task.update({'sandbox': {'pool_size': 2}})
    assert task.execution_route(name).engine == 'e2b'
    assert task.sandbox.pool_size == 2 and task.sandbox.default_config['template'] == 'mine'
    assert task.sandbox.manager_config['domain'] == 'example.org'
    assert task.sandbox.manager_config['api_key'].get_secret_value() == 'fake-management-key'
    task.update({'sandbox': {'engine': 'docker'}})
    assert task.execution_route(name).engine == 'docker'
    assert not task.sandbox.manager_config and not task.sandbox.default_config


def test_export_uses_only_current_config_names() -> None:
    task = TaskConfig(**BASE, use_sandbox=True, sandbox_type='docker', timeout=60, stream=True)
    saved = task.to_dict()
    assert not saved.keys() & {'timeout', 'stream', 'use_sandbox', 'sandbox_type', 'sandbox_manager_config'}
    assert saved['sandbox']['enabled'] and saved['sandbox']['engine'] == 'docker'
    assert saved['generation_config']['timeout'] == 60 and saved['generation_config']['stream']
    task.update({'generation_config': {'timeout': 7, 'stream': False}})
    task.update({'datasets': ['gsm8k']})
    assert task.generation_config.timeout == 7 and not task.generation_config.stream


@pytest.mark.parametrize(
    'settings',
    [
        {'timeout': -1},
        {'timeout': float('inf')},
        {'bridge': {'proxy_prt': 89}},
        {'bridge': {'proxy_port': 99999}},
        {'kwargs': {'auto_instal': True}},
    ],
)
def test_reject_unsupported_runner_options(settings: dict) -> None:
    with pytest.raises(ValueError):
        TaskConfig(**BASE, datasets=['gsm8k'], agent_config={'framework': 'codex', **settings}, sandbox='docker')


def test_claude_default_judge_uses_the_same_provider_endpoint() -> None:
    task = TaskConfig(
        model='demo',
        api_url='https://dashscope.aliyuncs.com/compatible-mode/v1',
        agent_config='claude-code',
        sandbox='docker',
    )
    judge = task.resolve_judge().models[0]
    assert judge.eval_type == 'anthropic_api'
    assert judge.api_url == 'https://dashscope.aliyuncs.com/apps/anthropic'


@pytest.mark.parametrize('selection', ['e2b', {'engine': 'e2b'}])
def test_reselecting_e2b_preserves_target_and_template(selection: str | dict) -> None:
    sandbox = {
        'engine': 'e2b',
        'manager_config': {'domain': 'sandbox.example.org', 'api_key': 'scoped-key'},
        'default_config': {'template': 'my-image'},
    }
    task = TaskConfig(**BASE, datasets=['simple_qa'], agent_config='codex', sandbox=sandbox)
    before = task.sandbox.model_copy(deep=True)
    task.update({'sandbox': selection})
    assert task.sandbox == before
    task.update({'sandbox': 'docker'})
    assert not task.sandbox.manager_config and not task.sandbox.default_config
