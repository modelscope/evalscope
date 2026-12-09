import pytest
from pydantic import ValidationError

from evalscope.project_eval.schema import EvalTask, ProjectEvalRunConfig


def task(**overrides: object) -> dict[str, object]:
    row: dict[str, object] = {
        'id': 't1',
        'version': 1,
        'question': '查余额',
        'system': '客服',
        'messages': [],
        'rubric': [{
            'id': 'c1',
            'criterion': '回答正确',
            'must_pass': True,
            'evidence_requirement': 'outcome',
        }],
        'checks': [{
            'id': 'j-1',
            'type': 'json_path',
            'path': 'state.json',
            'json_path': 'balance_cent',
            'expect': 200000,
        }],
        'exec': {
            'agent_url_env': 'EVAL_AGENT_URL',
            'trace': {'mode': 'auto'},
        },
        'source_refs': ['internal/agent/chat.go:123'],
        'origin': 'fact',
        'materials': [],
        'metadata': {},
    }
    row.update(overrides)
    return row


def test_loads_valid_task() -> None:
    loaded = EvalTask.model_validate(task())
    assert loaded.id == 't1'
    assert loaded.checks[0].type == 'json_path'


def test_loads_multi_turn_messages() -> None:
    messages = [{'role': 'user', 'content': '查余额'}, {'role': 'user', 'content': '谢谢'}]
    loaded = EvalTask.model_validate(task(messages=messages))
    assert len(loaded.messages) == 2


def test_rejects_empty_question() -> None:
    with pytest.raises(ValidationError):
        EvalTask.model_validate(task(question=''))


def test_rejects_empty_id() -> None:
    with pytest.raises(ValidationError):
        EvalTask.model_validate(task(id=''))


def test_rejects_duplicate_rubric_ids() -> None:
    with pytest.raises(ValidationError, match='rubric ids must be unique'):
        EvalTask.model_validate(task(rubric=[
            {'id': 'c1', 'criterion': 'a'},
            {'id': 'c1', 'criterion': 'b'},
        ]))


def test_rejects_duplicate_check_ids() -> None:
    with pytest.raises(ValidationError, match='check ids must be unique'):
        EvalTask.model_validate(task(checks=[
            {'id': 'j-1', 'type': 'file_exists', 'path': 'a.txt'},
            {'id': 'j-1', 'type': 'file_exists', 'path': 'b.txt'},
        ]))


def test_rejects_unknown_evidence_requirement() -> None:
    with pytest.raises(ValidationError):
        EvalTask.model_validate(task(rubric=[{
            'id': 'c1',
            'criterion': 'ok',
            'evidence_requirement': 'vibes',
        }]))


def test_rejects_empty_rubric() -> None:
    with pytest.raises(ValidationError):
        EvalTask.model_validate(task(rubric=[]))


def test_rejects_incomplete_check_specs() -> None:
    with pytest.raises(ValidationError):
        EvalTask.model_validate(task(checks=[{'id': 'h', 'type': 'http'}]))
    with pytest.raises(ValidationError):
        EvalTask.model_validate(task(checks=[{'id': 's', 'type': 'sqlite'}]))
    with pytest.raises(ValidationError):
        EvalTask.model_validate(task(checks=[{'id': 'j', 'type': 'json_path'}]))


def test_rejects_out_of_range_threshold() -> None:
    with pytest.raises(ValidationError):
        EvalTask.model_validate(task(pass_threshold=1.5))


def test_reference_fields_default_and_round_trip() -> None:
    loaded = EvalTask.model_validate(task())
    assert loaded.reference_answer == ''
    assert loaded.expected_facts == []
    assert loaded.forbidden_facts == []

    enriched = EvalTask.model_validate(
        task(reference_answer='余额 2000 元', expected_facts=['2000 元'], forbidden_facts=['9999 元'])
    )
    assert enriched.reference_answer == '余额 2000 元'
    assert enriched.expected_facts == ['2000 元']


def test_run_config_ignores_loader_keys() -> None:
    config = ProjectEvalRunConfig.model_validate({
        'local_path': '/tmp/eval.jsonl',
        'filters': {'remove_until': 'x'},
        'agent_url': 'http://127.0.0.1:8080',
    })
    assert config.agent_url == 'http://127.0.0.1:8080'
