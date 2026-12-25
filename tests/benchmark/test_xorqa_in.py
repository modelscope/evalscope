"""XorQA-IN: English and target-language answers are separate subsets with their own references and averages."""

import json
from pathlib import Path
from typing import Any

import pytest

from evalscope.api.benchmark import DataAdapter
from evalscope.api.dataset import Sample
from evalscope.api.evaluator import TaskState
from evalscope.api.metric import SampleScore
from evalscope.api.model import ModelOutput
from evalscope.api.registry import get_benchmark
from evalscope.benchmarks.indicgenbench.xorqa_in_adapter import SUBSET_LIST, subset_languages
from evalscope.config import TaskConfig
from evalscope.report import ReportGenerator

INSTRUCTION = 'Generate an answer in {} for the question based on the given passage:'


def _adapter(**dataset_args: Any) -> DataAdapter:
    args = {'xorqa_in': dataset_args} if dataset_args else {}
    return get_benchmark('xorqa_in', TaskConfig(model='mock', datasets=['xorqa_in'], dataset_args=args))


def _record(question: str, english: str, translated: str, lang: str) -> dict:
    return {
        'title': 't',
        'context': 'Delhi is the capital.',
        'question': question,
        'answers': [{'text': english, 'answer_start': 0}],
        'translated_answers': [{'text': translated, 'answer_start': -1}],
        'lang': lang,
        'split': 'dev',
        'oracle_question': '',
    }


CAPITAL = _record('राजधानी क्या है?', 'Delhi', 'दिल्ली।', 'hi')


def _sample(adapter: DataAdapter, subset: str, record: dict) -> Sample:
    adapter.current_subset_name = subset
    return adapter.record_to_sample(record)


def _score(adapter: DataAdapter, sample: Sample, completion: str) -> SampleScore:
    output = ModelOutput.from_content('mock', completion)
    return adapter.calculate_metrics(TaskState(model='mock', sample=sample, output=output, completed=True))


def _scores(adapter: DataAdapter, sample: Sample, completions: list[str]) -> list[SampleScore]:
    return [_score(adapter, sample.model_copy(update={'id': i}), text) for i, text in enumerate(completions)]


def test_subsets() -> None:
    assert len(SUBSET_LIST) == len(set(SUBSET_LIST)) == 57
    assert subset_languages('hi') == ('hi', 'hi')
    assert subset_languages('hi-en') == ('hi', 'en')
    assert subset_languages('en') == ('en', 'en')
    adapter = _adapter()
    assert adapter.subset_file('hi-en', 'test') == adapter.subset_file('hi', 'test') == 'xorqa_hi_test.json'
    groups = list(adapter.category_map.values())
    assert [groups.count(name) for name in ('xorqa_in_xx', 'xorqa_in_en', 'english')] == [28, 28, 1]


@pytest.mark.parametrize('subset', ['ne', 'ne-en', 'hi-ta', 'en-en', 'hi-', 'xx'])  # XorQA-IN has no Nepali
def test_unknown_subset_is_rejected(subset: str) -> None:
    with pytest.raises(ValueError, match='Unknown XorQA-IN subset'):
        _adapter().subset_file(subset, 'test')


def test_answer_language_selects_reference_and_prompt() -> None:
    adapter = _adapter()
    in_hindi, in_english = _sample(adapter, 'hi', CAPITAL), _sample(adapter, 'hi-en', CAPITAL)
    assert in_hindi.target == ['दिल्ली।'] and in_english.target == ['Delhi']
    passage = 'Delhi is the capital.\n\nQ: राजधानी क्या है?\nA:'
    assert adapter.format_prompt_template(in_hindi) == f'{INSTRUCTION.format("Hindi")}\n\n{passage}'
    assert adapter.format_prompt_template(in_english) == f'{INSTRUCTION.format("English")}\n\n{passage}'
    assert adapter.sample_to_fewshot(in_hindi).endswith('\nA: दिल्ली।')
    assert adapter.sample_to_fewshot(in_english).endswith('\nA: Delhi')


@pytest.mark.parametrize(
    ('subset', 'completion', 'squad', 'mlqa'),
    [
        ('hi', 'दिल्ली', 0.0, 1.0),  # the reference ends in a danda
        ('hi', 'दिल्ली।', 1.0, 1.0),
        ('hi', 'Delhi', 0.0, 0.0),
        ('hi-en', 'The Delhi.', 1.0, 1.0),
        ('hi-en', 'दिल्ली।', 0.0, 0.0),
    ],
)
def test_each_group_is_scored_against_its_own_answers(
    subset: str, completion: str, squad: float, mlqa: float
) -> None:
    for dataset_args, f1 in (({}, squad), ({'extra_params': {'normalization': 'mlqa'}}, mlqa)):
        adapter = _adapter(**dataset_args)
        assert _score(adapter, _sample(adapter, subset, CAPITAL), completion).score.value == {'f1': f1}


def test_report_keeps_answer_languages_apart() -> None:
    adapter = _adapter()
    # Per subset, the number of right answers and of questions; languages of different sizes weigh the same.
    results = {'hi': (1, 4), 'bo': (1, 1), 'hi-en': (1, 2), 'bo-en': (0, 3), 'en': (3, 4)}
    scores = {}
    for subset, (right, total) in results.items():
        sample = _sample(adapter, subset, _record('q?', 'Delhi', 'दिल्ली', subset_languages(subset)[0]))
        outputs = [sample.target[0]] * right + ['x'] * (total - right)
        scores[subset] = adapter.aggregate_scores(_scores(adapter, sample, outputs))
    report = ReportGenerator.generate_report(score_dict=scores, model_name='mock', data_adapter=adapter)
    (metric,) = report.metrics
    macro = {category.name[0]: category.macro_score for category in metric.categories}
    assert macro == pytest.approx({'xorqa_in_xx': 0.625, 'xorqa_in_en': 0.25, 'english': 0.75})


def _write(directory: Path, name: str, records: list) -> None:
    (directory / name).write_text(json.dumps({'examples': records, 'canary': 'x'}), encoding='utf-8')


def test_load_local_files(tmp_path: Path) -> None:
    rows = [_record(f'q{i}', f'en{i}', f'hi{i}', 'hi') for i in range(3)]
    _write(tmp_path, 'xorqa_hi_test.json', [_record('', ' ', ' ', 'hi'), *rows])
    _write(tmp_path, 'xorqa_hi_train.json', [_record(f'tq{i}', f'ten{i}', f'thi{i}', 'hi') for i in range(3)])
    test, fewshot = _adapter(dataset_id=str(tmp_path), subset_list=['hi', 'hi-en']).load()
    # The empty row is skipped, and both subsets read the same questions with their own answers.
    assert [sample.target for sample in test['hi']] == [['hi0'], ['hi1'], ['hi2']]
    assert [sample.target for sample in test['hi-en']] == [['en0'], ['en1'], ['en2']]
    assert [sample.target for sample in fewshot['hi']] == [['thi0']]
    assert [sample.target for sample in fewshot['hi-en']] == [['ten0']]


def test_load_rejects_rows_of_another_language(tmp_path: Path) -> None:
    _write(tmp_path, 'xorqa_hi_test.json', [_record('q', 'a', 'b', 'mr')])
    with pytest.raises(ValueError, match='expected `hi`'):
        _adapter(dataset_id=str(tmp_path), subset_list=['hi'], few_shot_num=0).load()
