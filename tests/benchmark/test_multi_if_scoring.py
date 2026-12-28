import json
from pathlib import Path
from unittest.mock import patch

import pytest

from evalscope import TaskConfig, run_task
from evalscope.api.evaluator.cache import ReviewResult
from evalscope.constants import ScoreStatus
from evalscope.models.mockllm import MockLLM


def test_checker_failure_on_second_turn_excludes_conversation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    records = []
    for instruction, arguments in [
        ('keywords:existence', {'keywords': ['bird']}),
        ('punctuation:no_comma', {}),
        ('change_case:capital_word_frequency', {'capital_frequency': 1, 'capital_relation': 'at least'}),
    ]:
        records.append({
            'language': 'English',
            'key': instruction,
            'turn_1_prompt': json.dumps({'content': 'Mention a bird.'}),
            'turn_1_instruction_id_list': json.dumps(['keywords:existence']),
            'turn_1_kwargs': json.dumps([json.dumps({'keywords': ['bird']})]),
            'turn_2_prompt': json.dumps({'content': instruction}),
            'turn_2_instruction_id_list': json.dumps([instruction]),
            'turn_2_kwargs': json.dumps([json.dumps(arguments)]),
        })
    dataset = tmp_path / 'data'
    dataset.mkdir()
    (dataset / 'train.jsonl').write_text('\n'.join(map(json.dumps, records)), encoding='utf-8')
    monkeypatch.setattr(MockLLM, 'default_output', 'A bird, at dawn.')
    config = TaskConfig(
        model='multi-if-mock',
        eval_type='mock_llm',
        datasets=['multi_if'],
        dataset_args={'multi_if': {'local_path': str(dataset), 'subset_list': ['English']}},
        work_dir=str(tmp_path / 'run'),
        no_timestamp=True,
    )
    with patch('evalscope.benchmarks.multi_if.multi_if_adapter.check_import'), patch(
        'nltk.word_tokenize', side_effect=LookupError('missing punkt_tab')
    ):
        report = run_task(config)['multi_if']

    summary = report.execution_summary
    reviews = (tmp_path / 'run/reviews/multi-if-mock/multi_if_English.jsonl').read_text(encoding='utf-8')
    items = [ReviewResult.model_validate_json(line).sample_score for line in reviews.splitlines()]
    scores = {item.sample_metadata['key']: item.score for item in items}
    assert (summary.requested, summary.succeeded, summary.errored) == (3, 2, 1)
    assert summary.incomplete
    assert (report.score, report.num) == (0.5, 2)
    assert scores['punctuation:no_comma'].status is ScoreStatus.SUCCESS
    assert scores['punctuation:no_comma'].value['turn_2_prompt_level_strict'] == 0.0
    failed = scores['change_case:capital_word_frequency']
    assert failed.status is ScoreStatus.EXCLUDED
    assert failed.value == {}
    assert 'punkt_tab' in failed.explanation
