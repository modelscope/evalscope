import json
from pathlib import Path

import pytest

from evalscope import TaskConfig, run_task
from evalscope.api.evaluator.cache import ReviewResult
from evalscope.constants import ScoreStatus
from evalscope.models.mockllm import MockLLM
from evalscope.utils.resource_utils import MIRROR_MAP


def test_unavailable_checker_is_excluded_but_wrong_answer_counts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip('emoji')
    pytest.importorskip('syllapy')
    pytest.importorskip('nltk')

    def unavailable(name: str) -> None:
        raise LookupError(f'missing {name}')

    # Loading the checkers eagerly probes punkt_tab, which these instructions do not use.
    monkeypatch.delitem(MIRROR_MAP, 'punkt_tab', raising=False)
    monkeypatch.setattr('evalscope.benchmarks.ifbench.instructions.check_nltk_data', unavailable)
    monkeypatch.setattr(MockLLM, 'default_output', '42')
    records = [
        {
            'key': 1,
            'prompt': 'Give one number, one word per line.',
            'instruction_id_list': ['count:numbers', 'format:newline'],
            'kwargs': [{'N': 1}, {}],
        },
        {'key': 2, 'prompt': 'Give two numbers.', 'instruction_id_list': ['count:numbers'], 'kwargs': [{'N': 2}]},
        {
            'key': 3,
            'prompt': 'Give one number and start with a verb.',
            'instruction_id_list': ['count:numbers', 'words:start_verb'],
            'kwargs': [{'N': 1}, {}],
        },
    ]
    dataset = tmp_path / 'data'
    dataset.mkdir()
    (dataset / 'train.jsonl').write_text('\n'.join(map(json.dumps, records)), encoding='utf-8')
    output = tmp_path / 'run'
    config = TaskConfig(
        model='ifbench-mock',
        eval_type='mock_llm',
        datasets=['ifbench'],
        dataset_args={'ifbench': {'local_path': str(dataset)}},
        work_dir=str(output),
        no_timestamp=True,
    )
    report = run_task(config)['ifbench']
    summary = report.execution_summary
    assert (summary.requested, summary.succeeded, summary.errored) == (3, 2, 1)
    assert summary.incomplete
    assert {m.identity.name: (m.num, m.score) for m in report.metrics} == {
        'prompt_level_strict': (2, 0.5),
        'prompt_level_loose': (2, 0.5),
        'inst_level_strict': (3, pytest.approx(2 / 3, abs=1e-4)),
        'inst_level_loose': (3, pytest.approx(2 / 3, abs=1e-4)),
    }
    reviews = (output / 'reviews/ifbench-mock/ifbench_default.jsonl').read_text(encoding='utf-8').splitlines()
    results = [ReviewResult.model_validate_json(line).sample_score for line in reviews]
    scores = {item.sample_metadata['key']: item.score for item in results}
    assert scores[2].status is ScoreStatus.SUCCESS
    assert scores[2].value['prompt_level_strict'] == 0.0
    assert scores[3].status is ScoreStatus.EXCLUDED
    assert scores[3].value == {}
    assert 'averaged_perceptron_tagger_eng' in scores[3].explanation
