import json

import pytest

from evalscope.api.dataset import MemoryDataset, Sample
from evalscope.api.messages import ChatMessageUser
from evalscope.api.model import GenerateConfig, Model
from evalscope.api.registry import get_benchmark
from evalscope.config import TaskConfig
from evalscope.constants import ScoreStatus
from evalscope.evaluator.evaluator import DefaultEvaluator
from evalscope.models.mockllm import MockLLM
from evalscope.utils.io_utils import OutputsStructure
from tests.api.judge.helpers import ScriptedJudge


@pytest.mark.parametrize(
    ('reply', 'status', 'scored', 'failures'),
    [
        ('not JSON', ScoreStatus.EXCLUDED, 0, {'parse_error': 1}),
        ('{"score": 1.0}', ScoreStatus.SUCCESS, 1, {}),
    ],
)
def test_report_preserves_judge_coverage(
    tmp_path, monkeypatch, reply, status, scored, failures,
):
    config = TaskConfig(
        model='mock-model',
        datasets=['beam'],
        judge={'models': [{'model_id': 'scripted'}]},
        eval_batch_size=1,
    )
    benchmark = get_benchmark('beam', config)
    benchmark.llm_judge = ScriptedJudge([reply])
    sample = Sample(
        id=0,
        input=[ChatMessageUser(content='Should the assistant abstain?')],
        metadata={'ability': 'abstention', 'rubric': ['This cannot be answered'], 'conversation_id': 'test'},
    )
    monkeypatch.setattr(benchmark, 'load_dataset', lambda: {'100K': MemoryDataset([sample])})
    model = Model(api=MockLLM(model_name='mock-model'), config=GenerateConfig())
    evaluator = DefaultEvaluator(benchmark, model, OutputsStructure(str(tmp_path)), config)

    report = evaluator.eval()

    assert bool(report.metrics) is bool(scored)
    assert report.execution_summary.incomplete == (scored == 0)
    saved = json.loads(next((tmp_path / 'reports').rglob('beam.json')).read_text(encoding='utf-8'))
    assert saved['judge_summary']['status'] == status.value
    assert saved['judge_summary']['scored'] == scored
    assert saved['judge_summary']['total'] == 1
    assert saved['judge_summary']['coverage'] == float(scored)
    assert saved['judge_summary']['failures'] == failures
