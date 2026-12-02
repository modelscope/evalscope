import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from evalscope.api.benchmark import BenchmarkMeta
from evalscope.api.evaluator import InferenceResult
from evalscope.benchmarks.project_eval.agent_clients import AgentProtocolError, AgentStep, AgentTurn, HttpTaskClient
from evalscope.benchmarks.project_eval.project_eval_adapter import ProjectEvalAdapter
from evalscope.config import TaskConfig
from evalscope.project_eval.checks import CheckResult
from evalscope.project_eval.schema import EvalTask, ProjectEvalRunConfig

META = BenchmarkMeta(name='project_eval', dataset_id='project_eval')

CHECKED_ROW: dict[str, Any] = {
    'id': 't1',
    'question': '查余额',
    'rubric': [{
        'id': 'c1',
        'criterion': '余额正确',
        'must_pass': True,
        'evidence_requirement': 'outcome',
    }],
    'checks': [{'id': 'j-1', 'type': 'file_exists', 'path': 'state.json'}],
    'exec': {'type': 'agent_api', 'protocol': 'rest_steps', 'trace': {'mode': 'auto'}},
}

ROW: dict[str, Any] = {
    'id': 't1',
    'version': 1,
    'question': '查余额',
    'system': '客服',
    'messages': [],
    'rubric': [{
        'id': 'c1',
        'criterion': '调用了 get_balance',
        'must_pass': True,
        'evidence_requirement': 'process',
    }],
    'checks': [],
    'exec': {
        'type': 'agent_api',
        'protocol': 'rest_steps',
        'agent_url_env': 'EVAL_AGENT_URL',
        'trace': {'mode': 'auto'},
        'session': {'id_from': 'sample_id'},
    },
    'source_refs': [],
    'origin': 'fact',
    'materials': [],
    'metadata': {},
}


def adapter_with(turn: AgentTurn | None) -> ProjectEvalAdapter:
    class StubClient:
        def chat(self, task: EvalTask, session_id: str, run_id: str | None = None) -> AgentTurn:
            assert turn is not None
            return turn

    adapter = ProjectEvalAdapter(benchmark_meta=META, task_config=None)
    adapter._client_for = lambda sample: StubClient()
    return adapter


def test_record_to_sample_keeps_metadata() -> None:
    adapter = adapter_with(None)
    sample = adapter.record_to_sample(ROW)
    assert sample.metadata['id'] == 't1'
    assert sample.target == ''


def test_reference_answer_becomes_sample_target() -> None:
    adapter = adapter_with(None)
    row = {**ROW, 'reference_answer': '当前余额 2000 元'}
    sample = adapter.record_to_sample(row)
    assert sample.target == '当前余额 2000 元'


def test_l2_turn_produces_trace_events() -> None:
    turn = AgentTurn(
        reply='余额 2000 元',
        trace_id='tr-1',
        steps=[AgentStep(
            type='tool',
            name='get_balance',
            arguments={},
            result={'balance_cent': 200000},
            elapsed_ms=12.0,
            raw={},
        )],
        state={'balance_cent': 200000},
        usage={'total_tokens': 20},
        trace_available=True,
    )
    adapter = adapter_with(turn)
    sample = adapter.record_to_sample(ROW)
    result = adapter._on_inference(None, sample)
    assert isinstance(result, InferenceResult)
    assert result.trace.trial_id == 'tr-1'
    assert sample.metadata['agent_state'] == {'balance_cent': 200000}
    assert [event.type.value for event in result.trace.events] == [
        'run_start',
        'tool_call',
        'tool_result',
        'submit',
        'run_end',
    ]


def test_l0_turn_marks_trace_unavailable() -> None:
    turn = AgentTurn(
        reply='余额 2000 元',
        trace_id=None,
        steps=[],
        state={},
        usage={},
        trace_available=False,
    )
    adapter = adapter_with(turn)
    result = adapter._on_inference(None, adapter.record_to_sample(ROW))
    assert result.trace.events[0].payload['trace_available'] is False


def test_messages_override_question() -> None:
    adapter = adapter_with(None)
    row = {**ROW, 'messages': [{'role': 'user', 'content': '第一轮'},
                               {'role': 'user', 'content': '确认'}]}
    sample = adapter.record_to_sample(row)
    assert [message.role for message in sample.input] == ['user', 'user']
    assert [message.content for message in sample.input] == ['第一轮', '确认']


def test_http_exec_uses_task_client() -> None:
    row = {
        **ROW,
        'exec': {
            'type': 'http',
            'base_url_env': 'EVAL_AGENT_URL',
            'request': {'method': 'POST', 'path': '/release', 'json': {'id': 'doc-1'}},
            'trace': {'mode': 'none'},
            'session': {'id_from': 'sample_id'},
        },
    }
    adapter = ProjectEvalAdapter(benchmark_meta=META, task_config=None)
    adapter._client_for = lambda sample: HttpTaskClient(
        'http://agent',
        transport=lambda method, url, body, timeout: {'reply': 'published', 'status': 'published'},
    )
    sample = adapter.record_to_sample(row)
    result = adapter._on_inference(None, sample)
    assert result.output.completion == 'published'
    assert sample.metadata['agent_state'] == {'reply': 'published', 'status': 'published'}
    assert 'run_id' not in sample.metadata
    assert result.trace.events[0].payload['trace_available'] is False


def test_reset_url_is_called_before_inference(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[str, int]] = []

    class Response:
        def raise_for_status(self) -> None:
            return None

    monkeypatch.setattr(
        'evalscope.benchmarks.project_eval.project_eval_adapter.requests.post',
        lambda url, timeout: calls.append((url, timeout)) or Response(),
    )
    turn = AgentTurn(reply='ok', steps=[], trace_available=False)
    adapter = adapter_with(turn)
    row = {
        **ROW,
        'exec': {**ROW['exec'], 'reset_url': 'http://127.0.0.1:9201/v1/eval/reset'},
    }
    adapter._on_inference(None, adapter.record_to_sample(row))
    assert calls == [('http://127.0.0.1:9201/v1/eval/reset', 10)]


def test_non_loopback_reset_url_is_rejected() -> None:
    turn = AgentTurn(reply='ok', steps=[], trace_available=False)
    adapter = adapter_with(turn)
    row = {
        **ROW,
        'exec': {**ROW['exec'], 'reset_url': 'http://example.com/reset'},
    }
    with pytest.raises(AgentProtocolError, match='loopback'):
        adapter._on_inference(None, adapter.record_to_sample(row))


def test_missing_project_root_with_checks_is_rejected() -> None:
    """The opt-in core fallback still requires a state root for local checks."""
    turn = AgentTurn(reply='ok', steps=[], trace_available=False)
    adapter = adapter_with(turn)
    adapter._run_config = lambda: ProjectEvalRunConfig(allow_core_check_fallback=True)
    row = {
        **ROW,
        'checks': [{'id': 'f-1', 'type': 'file_exists', 'path': 'state.json'}],
    }
    with pytest.raises(AgentProtocolError, match='missing project_root'):
        adapter._on_inference(None, adapter.record_to_sample(row))


def test_harness_without_check_results_does_not_read_live_state() -> None:
    """A harness that returns no checks must not credit an earlier run's state."""
    turn = AgentTurn(reply='ok', steps=[], trace_available=False)
    adapter = adapter_with(turn)
    sample = adapter.record_to_sample({
        **ROW,
        'checks': [{'id': 'f-1', 'type': 'file_exists', 'path': 'state.json'}],
    })
    adapter._on_inference(None, sample)
    saved = sample.metadata['runtime_checks']
    assert [result['status'] for result in saved] == ['unavailable']
    assert 'harness returned no check results' in saved[0]['error']


def test_remote_only_checks_do_not_require_project_root() -> None:
    adapter = ProjectEvalAdapter(benchmark_meta=META, task_config=None)
    row = {
        **ROW,
        'checks': [{
            'id': 'state-1',
            'type': 'http_json',
            'url': 'https://state.example/v1/state',
            'json_path': 'ok',
            'expect': True,
        }],
    }
    sample = adapter.record_to_sample(row)
    task = adapter._task_from_metadata(sample.metadata)
    assert adapter._root_for(task, sample.metadata) == Path.cwd()


def test_inline_trace_mode_requires_steps() -> None:
    turn = AgentTurn(reply='ok', steps=[], trace_available=False)
    adapter = adapter_with(turn)
    row = {
        **ROW,
        'exec': {**ROW['exec'], 'trace': {'mode': 'inline'}},
    }
    with pytest.raises(AgentProtocolError, match='trace.mode=inline'):
        adapter._on_inference(None, adapter.record_to_sample(row))


def test_trace_mode_none_clears_trace_id_and_capability() -> None:
    turn = AgentTurn(reply='ok', trace_id='tr-1', steps=[], trace_available=False)
    adapter = adapter_with(turn)
    row = {
        **ROW,
        'exec': {**ROW['exec'], 'trace': {'mode': 'none'}},
    }
    sample = adapter.record_to_sample(row)
    result = adapter._on_inference(None, sample)
    assert sample.metadata['agent_capability'] == 'L0'
    assert result.trace.trial_id is None


def test_duplicate_task_ids_are_rejected_at_load(tmp_path: Path) -> None:
    eval_set = tmp_path / 'eval_set.v1.jsonl'
    eval_set.write_text('\n'.join(json.dumps(ROW) for _ in range(2)), encoding='utf-8')
    config = TaskConfig(
        model='m',
        eval_type='mock_llm',
        datasets=['project_eval'],
        dataset_args={'project_eval': {'local_path': str(eval_set)}},
        work_dir=str(tmp_path / 'outputs'),
        no_timestamp=True,
    )
    adapter = ProjectEvalAdapter(
        benchmark_meta=BenchmarkMeta(name='project_eval', dataset_id=str(eval_set)),
        task_config=config,
    )
    with pytest.raises(ValueError, match='duplicate task id'):
        adapter.load_from_disk()


def test_repeats_above_one_is_rejected_before_expansion(tmp_path: Path) -> None:
    """One task with repeats=2 is not a duplicate; it is an unsupported stateful rerun."""
    eval_set = tmp_path / 'eval_set.v1.jsonl'
    eval_set.write_text(json.dumps(ROW), encoding='utf-8')
    config = TaskConfig(
        model='m',
        eval_type='mock_llm',
        datasets=['project_eval'],
        dataset_args={'project_eval': {'local_path': str(eval_set)}},
        repeats=2,
        work_dir=str(tmp_path / 'outputs'),
        no_timestamp=True,
    )
    adapter = ProjectEvalAdapter(
        benchmark_meta=BenchmarkMeta(name='project_eval', dataset_id=str(eval_set)),
        task_config=config,
    )
    with pytest.raises(ValueError, match='does not support repeats > 1'):
        adapter.load_from_disk()


def _harness_adapter(results_for: Callable[[str | None], list[CheckResult]]) -> ProjectEvalAdapter:
    class StubClient:
        def chat(self, task: EvalTask, session_id: str, run_id: str | None = None) -> AgentTurn:
            return AgentTurn(
                reply='已处理',
                trace_available=False,
                run_id=run_id,
                check_results=results_for(run_id),
            )

    adapter = ProjectEvalAdapter(benchmark_meta=META, task_config=None)
    adapter._client_for = lambda sample: StubClient()
    return adapter


def test_harness_check_results_are_saved_for_the_current_run() -> None:
    adapter = _harness_adapter(
        lambda run_id: [CheckResult(check_id='j-1', status='passed', evidence={'run_id': run_id})]
    )
    sample = adapter.record_to_sample(CHECKED_ROW)
    sample.metadata.pop('project_root', None)
    adapter._on_inference(None, sample)
    assert sample.metadata['run_id']
    saved = sample.metadata['runtime_checks']
    assert saved[0]['status'] == 'passed'
    assert saved[0]['evidence']['run_id'] == sample.metadata['run_id']
    assert sample.metadata['checks_fingerprint']


def test_harness_check_results_must_belong_to_the_current_run() -> None:
    adapter = _harness_adapter(lambda run_id: [CheckResult(check_id='j-1', status='passed')])
    sample = adapter.record_to_sample(CHECKED_ROW)
    client = adapter._client_for(sample)
    original = client.chat

    def stale_chat(task: EvalTask, session_id: str, run_id: str | None = None) -> AgentTurn:
        return original(task, session_id, run_id='stale-run')

    client.chat = stale_chat
    adapter._client_for = lambda sample: client
    with pytest.raises(AgentProtocolError, match='not tied to this run'):
        adapter._on_inference(None, sample)


def test_harness_check_results_must_match_task_checks() -> None:
    adapter = _harness_adapter(lambda run_id: [CheckResult(check_id='other', status='passed')])
    sample = adapter.record_to_sample(CHECKED_ROW)
    with pytest.raises(AgentProtocolError, match='do not match the task checks'):
        adapter._on_inference(None, sample)


def test_core_fallback_opt_in_reads_live_state(tmp_path: Path) -> None:
    """A run that explicitly opts in keeps the pre-harness behaviour for old integrations."""
    (tmp_path / 'state.json').write_text(json.dumps({'ok': True}), encoding='utf-8')
    adapter = ProjectEvalAdapter(benchmark_meta=META, task_config=None)
    adapter._run_config = lambda: ProjectEvalRunConfig(allow_core_check_fallback=True)
    adapter._client_for = lambda sample: _NoChecksClient()
    sample = adapter.record_to_sample({
        **CHECKED_ROW,
        'checks': [{'id': 'j-1', 'type': 'file_exists', 'path': 'state.json'}],
    })
    sample.metadata['project_root'] = str(tmp_path)
    adapter._on_inference(None, sample)
    assert sample.metadata['runtime_checks'][0]['status'] == 'passed'


class _NoChecksClient:
    def chat(self, task: EvalTask, session_id: str, run_id: str | None = None) -> AgentTurn:
        return AgentTurn(reply='已处理', trace_available=False)
