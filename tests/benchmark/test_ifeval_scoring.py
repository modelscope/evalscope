import json
from pathlib import Path
from unittest.mock import patch

import pytest

from evalscope import TaskConfig, run_task
from evalscope.api.evaluator.cache import ReviewResult
from evalscope.constants import ScoreStatus
from evalscope.models.mockllm import MockLLM


@pytest.mark.parametrize(
    ('instruction', 'kwargs', 'tokenizer'),
    [
        (
            'length_constraints:number_sentences',
            {'num_sentences': 1, 'relation': 'at least'},
            'evalscope.benchmarks.ifeval.instructions_util._get_sentence_tokenizer',
        ),
        (
            'change_case:capital_word_frequency',
            {'capital_frequency': 1, 'capital_relation': 'at least'},
            'nltk.word_tokenize',
        ),
    ],
    ids=['sentence-count', 'capital-word-count'],
)
def test_unavailable_checker_is_excluded_and_instruction_violation_scores_zero(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, instruction: str, kwargs: dict[str, int | str], tokenizer: str
) -> None:
    pytest.importorskip('nltk')
    pytest.importorskip('langdetect')

    records = [
        {
            'key': 1,
            'prompt': 'Mention a crane and avoid the word swan.',
            'instruction_id_list': ['keywords:existence', 'keywords:forbidden_words'],
            'kwargs': [{'keywords': ['crane']}, {'forbidden_words': ['swan']}],
        },
        {'key': 2, 'prompt': 'Avoid commas.', 'instruction_id_list': ['punctuation:no_comma'], 'kwargs': [{}]},
        {
            'key': 3,
            'prompt': 'Write a sentence with an uppercase word.',
            'instruction_id_list': [instruction],
            'kwargs': [kwargs],
        },
    ]
    dataset = tmp_path / 'data'
    dataset.mkdir()
    (dataset / 'train.jsonl').write_text('\n'.join(json.dumps(record) for record in records), encoding='utf-8')
    output = tmp_path / 'run'
    monkeypatch.setattr(MockLLM, 'default_output', 'A crane, folding paper.')
    config = TaskConfig(
        model='ifeval-mock',
        eval_type='mock_llm',
        datasets=['ifeval'],
        dataset_args={'ifeval': {'local_path': str(dataset)}},
        work_dir=str(output),
        no_timestamp=True,
    )
    with patch(tokenizer, side_effect=LookupError('missing punkt_tab')):
        report = run_task(config)['ifeval']

    summary = report.execution_summary
    assert (summary.requested, summary.succeeded, summary.errored) == (3, 2, 1)
    assert summary.incomplete
    assert {m.identity.name: (m.num, m.score) for m in report.metrics} == {
        'prompt_level_strict': (2, 0.5),
        'prompt_level_loose': (2, 0.5),
        'inst_level_strict': (3, pytest.approx(2 / 3, abs=1e-4)),
        'inst_level_loose': (3, pytest.approx(2 / 3, abs=1e-4)),
    }

    reviews = (output / 'reviews/ifeval-mock/ifeval_default.jsonl').read_text(encoding='utf-8').splitlines()
    sample_scores = [ReviewResult.model_validate_json(line).sample_score for line in reviews]
    scores = {item.sample_metadata['key']: item.score for item in sample_scores}
    assert scores[2].status is ScoreStatus.SUCCESS
    assert scores[2].value['prompt_level_strict'] == 0.0
    assert scores[3].status is ScoreStatus.EXCLUDED
    assert scores[3].value == {}
    assert 'punkt_tab' in scores[3].explanation
