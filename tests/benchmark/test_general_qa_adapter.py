# Copyright (c) Alibaba, Inc. and its affiliates.

import json
import math
from pathlib import Path
from typing import Any, Dict

import pytest

from evalscope.api.benchmark import BenchmarkMeta
from evalscope.api.dataset import Sample
from evalscope.api.evaluator import TaskState
from evalscope.api.metric import SampleScore
from evalscope.api.metric.semantics import MetricIdentity, MetricSelector
from evalscope.api.model import ModelOutput
from evalscope.api.registry import BENCHMARK_REGISTRY, get_benchmark
from evalscope.benchmarks.general_qa.general_qa_adapter import PROMPT_TEMPLATE, GeneralQAAdapter
from evalscope.benchmarks.general_qa_vqa_metrics import METRIC_SCORE_KEYS
from evalscope.config import TaskConfig
from evalscope.evaluation_versioning import ResolvedBenchmarkSpec

ROUGE_KEYS = METRIC_SCORE_KEYS['Rouge']
BLEU_KEYS = METRIC_SCORE_KEYS['BLEU']


def _adapter(metric_list: list[str]) -> GeneralQAAdapter:
    return GeneralQAAdapter(
        benchmark_meta=BenchmarkMeta(
            name='general_qa',
            dataset_id='dummy',
            eval_split='test',
            pretty_name='General-QA',
            description='General QA test adapter.',
            metric_list=metric_list,
            primary_metric=MetricSelector(
                name='rouge', aggregation='mean', dimensions={'variant': 'l', 'statistic': 'recall'}
            ),
        ),
        task_config=TaskConfig(datasets=['general_qa']),
    )


def _task_state() -> TaskState:
    return TaskState(model='mock-model', sample=Sample(input='question', target='answer'))


def _rouge_values(value: float) -> Dict[str, float]:
    return dict.fromkeys(ROUGE_KEYS, value)


def _raise_metric_error(*args: Any, **kwargs: Any) -> Dict[str, float]:
    raise LookupError('metric exploded')


@pytest.mark.parametrize('benchmark', ['general_qa', 'general_vqa'])
@pytest.mark.parametrize(('answer', 'prediction', 'recall', 'bleu'), [
    ([0, 'zero'], '0', 1.0, 1.0),
    (['zero', 0, ' 0 '], '0', 1.0, 1.0),
    (['北京', '北京市'], '北京', 1.0, 1.0),
    (['one', 'two'], 'three', 0.0, 0.0),
    ('a b\nc d', 'a b', 0.5, math.exp(-1)),
])
def test_general_qa_and_vqa_score_accepted_answers(
    benchmark, answer, prediction, recall, bleu, monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Avoid downloading NLTK sentence data for these whitespace-separated English tokens.
    monkeypatch.setattr('nltk.word_tokenize', str.split)
    adapter = get_benchmark(benchmark, TaskConfig(model='mock', datasets=[benchmark]))
    sample = adapter.record_to_sample({'messages': [{'role': 'user', 'content': 'Question?'}], 'answer': answer})
    sample.id = 0
    state = TaskState(model='mock', sample=sample, output=ModelOutput.from_content('mock', prediction), completed=True)

    score = adapter.calculate_metrics(state).score

    assert not score.metadata.get('metric_errors')
    assert score.value['Rouge-L-R'] == pytest.approx(recall)
    assert score.value['bleu-1'] == pytest.approx(bleu)


class TestGeneralQAAdapterMatchScore:

    def test_incomplete_alternative_keeps_the_metric_error_schema(self, monkeypatch: pytest.MonkeyPatch) -> None:
        def partial_scores(predict, reference):
            return _rouge_values(1.0) if reference == ['first'] else {'Rouge-L-F': 0.0}

        monkeypatch.setattr('evalscope.metrics.utils.rouge.compute_rouge_score_one_sample_zh', partial_scores)
        state = TaskState(model='mock', sample=Sample(input='question', target=['first', 'second']))
        score = _adapter(['Rouge']).match_score('first', 'first', state.target, state)

        assert score.value == dict.fromkeys(ROUGE_KEYS, 0.0)
        assert 'MetricScoringError' in score.metadata['metric_errors']['Rouge']

    def test_rouge_error_returns_real_zero_score_schema(self, monkeypatch: pytest.MonkeyPatch) -> None:
        adapter = _adapter(['Rouge'])
        monkeypatch.setattr(
            'evalscope.metrics.utils.rouge.compute_rouge_score_one_sample_zh', _raise_metric_error
        )

        score = adapter.match_score('pred', 'pred', 'answer', _task_state())

        assert score is not None
        assert score.value == dict.fromkeys(ROUGE_KEYS, 0.0)
        assert score.main_score_name == 'Rouge-L-R'
        assert score.metadata['metric_errors']['Rouge'] == 'LookupError: metric exploded'

    def test_rouge_error_is_counted_in_aggregation(self, monkeypatch: pytest.MonkeyPatch) -> None:
        adapter = _adapter(['Rouge'])
        call_count = 0

        def succeed_then_fail(*args: Any, **kwargs: Any) -> Dict[str, float]:
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                return _rouge_values(1.0)
            raise LookupError('metric exploded')

        monkeypatch.setattr(
            'evalscope.metrics.utils.rouge.compute_rouge_score_one_sample_zh', succeed_then_fail
        )
        scores = [
            SampleScore(score=adapter.match_score('answer', 'answer', 'answer', _task_state()), sample_id=0),
            SampleScore(score=adapter.match_score('pred', 'pred', 'answer', _task_state()), sample_id=1),
        ]

        rouge_l_recall = next(
            item
            for item in adapter.aggregate_scores(scores)
            if item.identity
            == MetricIdentity(
                name='rouge', aggregation='mean', dimensions={'variant': 'l', 'statistic': 'recall'}
            )
        )

        assert rouge_l_recall.score == 0.5
        assert rouge_l_recall.num == 2

    def test_all_metric_errors_keep_zero_primary_in_report(self, monkeypatch: pytest.MonkeyPatch) -> None:
        adapter = _adapter(['Rouge', 'BLEU'])
        monkeypatch.setattr(
            'evalscope.metrics.utils.rouge.compute_rouge_score_one_sample_zh', _raise_metric_error
        )
        monkeypatch.setattr('evalscope.metrics.bleu_ngram_one_sample', _raise_metric_error)
        sample_score = SampleScore(score=adapter.match_score('pred', 'pred', 'answer', _task_state()), sample_id=0)

        report = adapter.generate_report(
            {'test': adapter.aggregate_scores([sample_score])}, model_name='mock-model', output_dir=''
        )

        assert report.primary_metric is not None
        assert report.primary_metric.identity.name == 'rouge'
        assert report.primary_metric.score == 0.0
        assert report.primary_metric.num == 1

    def test_bleu_error_keeps_successful_rouge_values(self, monkeypatch: pytest.MonkeyPatch) -> None:
        adapter = _adapter(['Rouge', 'BLEU'])
        monkeypatch.setattr(
            'evalscope.metrics.utils.rouge.compute_rouge_score_one_sample_zh',
            lambda *args, **kwargs: _rouge_values(1.0),
        )
        monkeypatch.setattr('evalscope.metrics.bleu_ngram_one_sample', _raise_metric_error)

        score = adapter.match_score('answer', 'answer', 'answer', _task_state())

        assert score.value['Rouge-L-R'] == 1.0
        assert {key: score.value[key] for key in BLEU_KEYS} == dict.fromkeys(BLEU_KEYS, 0.0)
        assert score.metadata['metric_errors']['BLEU'] == 'LookupError: metric exploded'


class TestGeneralQAAdapterMetadata:

    def test_evaluation_version(self) -> None:
        assert BENCHMARK_REGISTRY['general_qa'].evaluation_version == 'v1.5'


class TestGeneralQAAdapterRecordToSample:

    def test_query_answer_record(self) -> None:
        sample = _adapter(['Rouge']).record_to_sample({'question': 'Q?', 'answer': 'A.'})

        assert sample.input[-1].text == 'Q?'
        assert sample.target == 'A.'

    @pytest.mark.parametrize(
        ('record', 'target'),
        [
            ({'query': 'Q?', 'response': 0}, '0'),
            ({'query': 'Q?', 'response': 42}, '42'),
            ({'question': 'Q?', 'answer': 2.5}, '2.5'),
            ({'question': 'Q?', 'answer': [1, 'one']}, ['1', 'one']),
            ({'question': 'Q?', 'answer': '', 'response': 'A.'}, 'A.'),
            ({'question': 'Q?', 'answer': False, 'response': 'No'}, 'No'),
            ({'question': 'Q?', 'answer': False}, ''),
            ({'question': 'Q?', 'answer': True}, 'True'),
            ({'question': 'Q?'}, ''),
        ],
    )
    def test_json_answer_is_rendered_as_text(self, record: Dict[str, Any], target: Any) -> None:
        # JSONL keeps numbers as numbers: 0 must not fall through to an empty reference.
        assert _adapter(['Rouge']).record_to_sample(record).target == target

    def test_numeric_jsonl_answers_load(self, tmp_path: Path) -> None:
        rows = [{'query': 'How many moons does Venus have?', 'response': 0}, {'query': '6 x 7?', 'response': 42}]
        (tmp_path / 'example.jsonl').write_text('\n'.join(json.dumps(row) for row in rows), encoding='utf-8')
        task_config = TaskConfig(
            model='mock',
            eval_type='mock_llm',
            datasets=['general_qa'],
            dataset_args={'general_qa': {'local_path': str(tmp_path), 'subset_list': ['example']}},
        )

        dataset = get_benchmark('general_qa', config=task_config).load_dataset()

        assert [sample.target for sample in dataset['example']] == ['0', '42']

    @pytest.mark.parametrize(
        ('override', 'prefix'),
        [
            ({}, ''),
            ({'prompt_template': None}, ''),
            ({'prompt_template': ''}, ''),
            ({'prompt_template': ' \n\t '}, ''),
            ({'prompt_template': 'Reply in one word: {question}'}, 'Reply in one word: '),
            ({'prompt_template': 'Reply in one word: {query}'}, 'Reply in one word: '),
            ({'prompt_template': PROMPT_TEMPLATE}, '请回答问题\n'),
        ],
    )
    def test_prompt_template_applies_only_to_plain_questions(
        self, tmp_path: Path, override: dict[str, str | None], prefix: str
    ) -> None:
        history = [
            {'role': 'system', 'content': 'Authored system'},
            {'role': 'user', 'content': 'Name a color.'},
            {'role': 'assistant', 'content': 'Blue.'},
            {'role': 'user', 'content': 'What did you say?'},
        ]
        query = 'What does {query} mean?'
        question = 'How many moons does Venus have?'
        rows = [
            {'query': query, 'response': 'A.'},
            {'question': question, 'system': 'Record system', 'answer': 0},
            {'messages': history, 'query': 'Ignored query', 'system': 'Ignored system', 'answer': ['blue', 'Blue']},
        ]
        (tmp_path / 'example.jsonl').write_text('\n'.join(json.dumps(row) for row in rows), encoding='utf-8')
        config = TaskConfig(
            model='mock',
            eval_type='mock_llm',
            datasets=['general_qa'],
            dataset_args={
                'general_qa': {
                    'local_path': str(tmp_path),
                    'subset_list': ['example'],
                    'system_prompt': 'Fallback system',
                    **override,
                }
            },
        )

        adapter = get_benchmark('general_qa', config)
        dataset = adapter.load_dataset()['example']

        assert [[(message.role, message.text) for message in sample.input] for sample in dataset] == [
            [('system', 'Fallback system'), ('user', prefix + query)],
            [('system', 'Record system'), ('user', prefix + question)],
            [(message['role'], message['content']) for message in history],
        ]
        assert [sample.target for sample in dataset] == ['A.', '0', ['blue', 'Blue']]
        expected_template = override.get('prompt_template') if prefix else None
        assert ResolvedBenchmarkSpec.from_adapter(adapter, config).prompt_template == expected_template
