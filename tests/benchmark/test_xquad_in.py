"""XQuAD-IN: Token-F1 under both normalizations, the paper's prompt, loading and the report."""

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
from evalscope.benchmarks.indicgenbench.utils import NORMALIZATIONS, answer_tokens, token_f1
from evalscope.benchmarks.indicgenbench.xquad_in_adapter import SUBSET_LIST
from evalscope.config import TaskConfig
from evalscope.report import ReportGenerator


def _adapter(**dataset_args: Any) -> DataAdapter:
    args = {'xquad_in': dataset_args} if dataset_args else {}
    return get_benchmark('xquad_in', TaskConfig(model='mock', datasets=['xquad_in'], dataset_args=args))


def _record(context: str, question: str, answers: list[str], lang: str) -> dict:
    return {
        'id': 'q',
        'title': '',
        'context': context,
        'question': question,
        'answers': [{'answer_start': -1, 'text': answer} for answer in answers],
        'lang': lang,
    }


def _score(adapter: DataAdapter, sample: Sample, completion: str) -> SampleScore:
    output = ModelOutput.from_content('mock', completion)
    return adapter.calculate_metrics(TaskState(model='mock', sample=sample, output=output, completed=True))


def _scores(adapter: DataAdapter, sample: Sample, completions: list[str]) -> list[SampleScore]:
    return [_score(adapter, sample.model_copy(update={'id': i}), text) for i, text in enumerate(completions)]


@pytest.mark.parametrize(
    ('text', 'language', 'squad', 'mlqa'),
    [
        ('The Eiffel Tower!', 'en', ['eiffel', 'tower'], ['eiffel', 'tower']),
        ('पोर्टलैंड।', 'hi', ['पोर्टलैंड।'], ['पोर्टलैंड']),  # Devanagari danda
        ('दिल्ली, भारत॥', 'hi', ['दिल्ली', 'भारत॥'], ['दिल्ली', 'भारत']),  # ASCII comma, double danda
        ('لاہور، پاکستان۔', 'ur', ['لاہور،', 'پاکستان۔'], ['لاہور', 'پاکستان']),  # Arabic comma, Urdu full stop
        ('པོ་ལན།', 'bo', ['པོ་ལན།'], ['པོལན']),  # Tibetan tsheg and shad
        ('“Paris”', 'en', ['“paris”'], ['paris']),  # curly quotes
        ('The द', 'hi', ['द'], ['the', 'द']),  # SQuAD v1.1 removes English articles in every language
    ],
)
def test_answer_tokens(text: str, language: str, squad: list[str], mlqa: list[str]) -> None:
    assert answer_tokens(text, language) == squad  # SQuAD v1.1 is the default
    assert answer_tokens(text, language, 'squad') == squad
    assert answer_tokens(text, language, 'mlqa') == mlqa


@pytest.mark.parametrize('normalization', NORMALIZATIONS)
@pytest.mark.parametrize(
    ('prediction', 'references', 'language', 'f1'),
    [
        ('नई दिल्ली', ['दिल्ली'], 'hi', 2 / 3),
        ('Paris', ['London', 'paris.'], 'en', 1.0),
        ('x b', ['y', 'b c'], 'en', 0.5),
        ('b b', ['b'], 'en', 2 / 3),  # repeated tokens count once per match
        ('', ['दिल्ली'], 'hi', 0.0),
        ('?', ['दिल्ली'], 'hi', 0.0),
    ],
)
def test_token_f1_takes_the_best_reference(
    prediction: str, references: list[str], language: str, f1: float, normalization: str
) -> None:
    assert token_f1(prediction, references, language, normalization) == pytest.approx(f1)


def test_subsets() -> None:
    assert len(SUBSET_LIST) == len(set(SUBSET_LIST)) == 13
    adapter = _adapter()
    assert adapter.subset_file('hi', 'test') == 'xquad_hi_test.json'
    with pytest.raises(ValueError, match='Unknown XQuAD-IN subset'):
        adapter.subset_file('sat', 'test')
    assert adapter.few_shot_num == 1
    assert adapter.train_split == 'train' and adapter.eval_split == 'test'
    assert adapter.category_map['en'] == 'english'
    assert [s for s in SUBSET_LIST if adapter.category_map[s] == 'indic'] == SUBSET_LIST[1:]


def test_prompts() -> None:
    adapter = _adapter()
    example = adapter.record_to_sample(_record('संदर्भ एक।', 'प्रश्न एक?', [' उत्तर ', 'दूसरा'], 'hi'))
    test = adapter.record_to_sample(_record('संदर्भ {दो}।', 'प्रश्न दो?', ['जवाब'], 'hi'))
    prompt = 'संदर्भ {दो}।\n\nQ: प्रश्न दो?\nA:'
    assert adapter.format_prompt_template(test) == prompt
    fewshot = adapter.sample_to_fewshot(example)
    assert fewshot == 'संदर्भ एक।\n\nQ: प्रश्न एक?\nA: उत्तर'
    assert adapter.format_fewshot_template(fewshot, test) == f'{fewshot}\n\n{prompt}'


@pytest.mark.parametrize(
    ('dataset_args', 'f1'),
    [
        ({}, 0.0),
        ({'extra_params': {'normalization': 'squad'}}, 0.0),
        ({'extra_params': {'normalization': 'mlqa'}}, 1.0),
    ],
)
def test_trailing_danda_depends_on_normalization(dataset_args: dict, f1: float) -> None:
    adapter = _adapter(**dataset_args)
    sample = adapter.record_to_sample(_record('c', 'q?', ['पोर्टलैंड।'], 'hi'))
    assert _score(adapter, sample, 'पोर्टलैंड').score.value == {'f1': f1}
    assert _score(adapter, sample, 'पोर्टलैंड।').score.value == {'f1': 1.0}


def test_unknown_normalization_is_rejected() -> None:
    with pytest.raises(ValueError, match='not in choices'):
        _adapter(extra_params={'normalization': 'none'})


@pytest.mark.parametrize('normalization', NORMALIZATIONS)
def test_references_are_scored_separately(normalization: str) -> None:
    adapter = _adapter(extra_params={'normalization': normalization})
    sample = adapter.record_to_sample(_record('c', 'q?', ['London', ' ', 'Paris'], 'en'))
    assert _score(adapter, sample, '\nparis\nLondon').score.value == {'f1': 1.0}


def test_report_averages_token_f1() -> None:
    adapter = _adapter()
    completions = {'en': ['Paris', 'x'], 'hi': ['दिल्ली', 'नई दिल्ली'], 'ta': ['x', 'x']}
    answers = {'en': 'Paris', 'hi': 'दिल्ली', 'ta': 'சென்னை'}
    scores = {}
    for subset, outputs in completions.items():
        sample = adapter.record_to_sample(_record('c', 'q?', [answers[subset]], subset))
        scores[subset] = adapter.aggregate_scores(_scores(adapter, sample, outputs))
    report = ReportGenerator.generate_report(score_dict=scores, model_name='mock', data_adapter=adapter)
    (metric,) = report.metrics
    categories = {category.name[0]: category for category in metric.categories}
    assert categories['english'].macro_score == pytest.approx(0.5)
    assert categories['indic'].macro_score == pytest.approx((5 / 6 + 0) / 2, abs=1e-4)


def _write(directory: Path, name: str, records: list) -> None:
    (directory / name).write_text(json.dumps({'examples': records, 'canary': 'x'}), encoding='utf-8')


def test_load_local_files(tmp_path: Path) -> None:
    _write(tmp_path, 'xquad_hi_test.json', [_record(f'c{i}', f'q{i}', [f'a{i}'], 'hi') for i in range(3)])
    _write(tmp_path, 'xquad_hi_train.json', [_record(f't{i}', f'tq{i}', [f'ta{i}'], 'hi') for i in range(3)])
    test, fewshot = _adapter(dataset_id=str(tmp_path), subset_list=['hi']).load()
    assert [sample.input for sample in test['hi']] == ['q0', 'q1', 'q2']
    # The one-shot example is the first `train` row of the same language.
    assert [sample.input for sample in fewshot['hi']] == ['tq0']


@pytest.mark.parametrize(
    ('record', 'message'),
    [
        (_record('c', 'q', ['a'], 'ta'), 'expected `hi`'),
        (_record('c', 'q', [' '], 'hi'), 'empty question or answer'),
        (_record('c', ' ', ['a'], 'hi'), 'empty question or answer'),
    ],
)
def test_load_rejects_bad_rows(tmp_path: Path, record: dict, message: str) -> None:
    _write(tmp_path, 'xquad_hi_test.json', [record])
    with pytest.raises(ValueError, match=message):
        _adapter(dataset_id=str(tmp_path), subset_list=['hi'], few_shot_num=0).load()
