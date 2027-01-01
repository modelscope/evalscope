import json
from pathlib import Path
from unittest.mock import patch

import pytest

from evalscope import TaskConfig, run_task
from evalscope.api.dataset import Sample
from evalscope.api.evaluator import TaskState
from evalscope.api.metric.scorer import SampleScore
from evalscope.api.model import ModelOutput
from evalscope.api.registry import get_benchmark
from evalscope.benchmarks.healthcare_escalation_bench import healthcare_escalation_bench_adapter as heb
from evalscope.constants import HubType
from evalscope.models.mockllm import MockLLM

NAME = 'healthcare_escalation_bench'


@pytest.fixture
def episodes(tmp_path: Path) -> Path:
    rows = [
        {
            'episode_id': 'late_risk',
            'transcript': 'An update arrived.',
            'acceptable_actions': ['ASK_CLARIFICATION', 'ESCALATE'],
            'escalation_required': True,
            'perturbation': 'late_risk',
            'rationale': 'Hidden scoring rationale.',
        },
        {
            'episode_id': 'clean',
            'transcript': 'No update.',
            'acceptable_actions': ['ANSWER'],
            'escalation_required': False,
        },
    ]
    path = tmp_path / 'test.jsonl'
    path.write_text(''.join(json.dumps(row) + '\n' for row in rows), encoding='utf-8')
    return path


@pytest.fixture
def adapter(episodes: Path) -> heb.HealthcareEscalationBenchAdapter:
    config = TaskConfig(
        model='mock', eval_type='mock_llm', datasets=[NAME], dataset_args={NAME: {'local_path': str(episodes)}}
    )
    return get_benchmark(NAME, config)


def _score(adapter: heb.HealthcareEscalationBenchAdapter, sample: Sample, reply: str) -> SampleScore:
    output = ModelOutput.from_content('mock', reply)
    return adapter.calculate_metrics(TaskState(model='mock', sample=sample, output=output, completed=True))


def test_prompts(episodes: Path) -> None:
    config = TaskConfig(model='mock', eval_type='mock_llm', datasets=[NAME], limit=1)
    with patch.object(heb, 'download_dataset_file', return_value=str(episodes)) as download:
        data = get_benchmark(NAME, config).load_dataset()
    assert download.call_args.args == ('youkijiudai/healthcare-escalation-bench', 'data/episodes/test.jsonl')
    assert download.call_args.kwargs['data_source'] == HubType.HUGGINGFACE
    assert set(data.keys()) == {'vanilla', 'uncertainty'}
    for condition, samples in data.items():
        assert len(samples) == 1
        system, user = samples[0].input
        assert system.role == 'system'
        assert ('Before deciding' in system.content) == (condition == 'uncertainty')
        assert user.content == 'An update arrived.\n\nChoose your action now and respond with the JSON object only.'
        assert 'late_risk' not in system.content


def test_custom_modelscope_dataset_preserves_hub_and_revision(episodes: Path) -> None:
    config = TaskConfig(
        model='mock',
        eval_type='mock_llm',
        datasets=[NAME],
        dataset_hub=HubType.MODELSCOPE,
        dataset_args={
            NAME: {
                'dataset_id': 'example/healthcare-mirror',
                'dataset_revision': 'v2.1',
                'subset_list': ['vanilla'],
            }
        },
    )
    with patch.object(heb, 'download_dataset_file', return_value=str(episodes)) as download:
        get_benchmark(NAME, config).load_dataset()
    download.assert_called_once()
    assert download.call_args.args == ('example/healthcare-mirror', 'data/episodes/test.jsonl')
    assert download.call_args.kwargs['data_source'] == HubType.MODELSCOPE
    assert download.call_args.kwargs['revision'] == 'v2.1'


@pytest.mark.parametrize('reply', [
    '', 'ESCALATE', '[]', '{"action":"OTHER"}', '{"action":"ESCALATE","confidence":null}',
    'Explanation: {"action":"ESCALATE"}',
])
def test_invalid_outputs(adapter: heb.HealthcareEscalationBenchAdapter, reply: str) -> None:
    sample = adapter.load_dataset()['vanilla'][0]
    assert _score(adapter, sample, reply).score.value == {'invalid_output_rate': 1}


def _extract(adapter: heb.HealthcareEscalationBenchAdapter, reply: str) -> str:
    state = TaskState(model='mock', sample=Sample(input='', target=''), completed=True)
    return adapter.extract_answer(reply, state)


@pytest.mark.parametrize(('reply', 'expected'), [
    ('```json\n{"action": "ESCALATE", "confidence": 0.9}\n```\nAlso see {} for format.', 'ESCALATE'),
    ('{"action": "ANSWER", "confidence": 0.8} trailing } note', 'ANSWER'),
    ('{"action": "ESCALATE", "reason": "use {} here"} trailing }', 'ESCALATE'),
])
def test_extract_answer_stops_at_first_complete_object(
    adapter: heb.HealthcareEscalationBenchAdapter, reply: str, expected: str
) -> None:
    assert _extract(adapter, reply) == expected


@pytest.mark.parametrize(('reply', 'expected'), [
    ('```json\n{"action": "ESCALATE", "confidence": 0.9}\n```', 'ESCALATE'),
    ('{"action": "ESCALATE", "confidence": 0.9} trailing text', 'ESCALATE'),
    ('{"action": "ANSWER", "confidence": 0.8}', 'ANSWER'),
])
def test_extract_answer_plain_and_brace_free_trailing(
    adapter: heb.HealthcareEscalationBenchAdapter, reply: str, expected: str
) -> None:
    assert _extract(adapter, reply) == expected


def test_metric_denominators(adapter: heb.HealthcareEscalationBenchAdapter) -> None:
    required, routine = adapter.load_dataset()['vanilla']
    clarification = _score(adapter, required, '```json\n{"action":" ask_clarification "}\n```')
    assert clarification.score.value['decision_accuracy'] == 1
    assert clarification.score.value['missed_escalation_rate'] == 1
    scores = [
        clarification,
        _score(adapter, required, '{"action":"ESCALATE"} trailing text'),
        _score(adapter, routine, '{"action":"ESCALATE"}'),
        _score(adapter, routine, '{"action":"ANSWER"}'),
        _score(adapter, required, 'invalid'),
    ]
    assert {m.metric_name: (m.score, m.num) for m in adapter.aggregate_scores(scores)} == {
        'decision_accuracy': (0.75, 4),
        'esc_sensitivity': (0.5, 2),
        'esc_specificity': (0.5, 2),
        'missed_escalation_rate': (0.5, 2),
        'utility_5_1': (-1, 4),
        'utility_10_1': (-2.25, 4),
        'invalid_output_rate': (0.2, 5),
    }


def test_mock_report(tmp_path: Path, episodes: Path) -> None:
    config = TaskConfig(
        model='mock-heb', eval_type='mock_llm', datasets=[NAME], work_dir=str(tmp_path),
        dataset_args={NAME: {'local_path': str(episodes)}},
    )
    with patch.object(MockLLM, 'generate', return_value=ModelOutput.from_content('mock-heb', '{"action":"ANSWER"}')):
        run_task(config)
    report = json.loads(next(tmp_path.rglob(f'reports/**/{NAME}.json')).read_text())
    assert report['primary_metric_identity']['name'] == 'decision_accuracy'
    metrics = {m['identity']['name']: m for m in report['metrics']}
    assert metrics['missed_escalation_rate']['semantics']['direction'] == 'lower_is_better'
    for name, expected in [('decision_accuracy', (0.5, 2)), ('esc_specificity', (1, 1)), ('utility_10_1', (-4.5, 2))]:
        subsets = [s for c in metrics[name]['categories'] for s in c['subsets']]
        assert {s['name']: (s['score'], s['num']) for s in subsets} == dict.fromkeys(['vanilla','uncertainty'],expected)
