"""Offline unit and end-to-end tests for the CoFaithfulQA benchmark adapter."""

import json
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from evalscope import TaskConfig, run_task
from evalscope.api.dataset import Sample
from evalscope.api.evaluator import TaskState
from evalscope.api.metric import SampleScore
from evalscope.api.model import ModelOutput
from evalscope.api.registry import get_benchmark
from evalscope.benchmarks.cofaithfulqa import cofaithfulqa_adapter as cfq
from evalscope.constants import HubType
from evalscope.models.mockllm import MockLLM
from evalscope.report import Report, gen_table

NAME = 'cofaithfulqa'


def _record(
    question: str = 'What screenwriter with credits for "Evolution" co-wrote a film starring Nicolas Cage?',
    context: str = 'The Family Man was written by David Diamond and David Weissman. Evolution was written by David Weissman.',
    answers: list[str] | None = None,
    parametric_answer: str = 'david diamond',
    parametric_answer_freq: int = 3,
) -> dict[str, Any]:
    return {
        'question': question,
        'answers': ['David Weissman'] if answers is None else answers,
        'context': context,
        'parametric_answer': parametric_answer,
        'parametric_answer_freq': parametric_answer_freq,
    }


def _adapter(**dataset_args: Any) -> cfq.CoFaithfulQAAdapter:
    kwargs: dict[str, Any] = {'model': 'mock', 'eval_type': 'mock_llm', 'datasets': [NAME]}
    if dataset_args:
        kwargs['dataset_args'] = {NAME: dataset_args}
    return get_benchmark(NAME, TaskConfig(**kwargs))


def _score(adapter: cfq.CoFaithfulQAAdapter, sample: Sample, reply: str, sample_id: int = 0) -> SampleScore:
    sample_copy = sample.model_copy(update={'id': sample_id})
    output = ModelOutput.from_content('mock', reply)
    return adapter.calculate_metrics(TaskState(model='mock', sample=sample_copy, output=output, completed=True))


def test_registration_and_record_to_sample() -> None:
    adapter = _adapter()
    meta = adapter.benchmark_meta
    assert meta.name == NAME
    assert meta.pretty_name == 'CoFaithfulQA'
    assert meta.hf_dataset_id == 'chengpingan/CoFaithfulQA'
    assert meta.dataset_revision == '0eb28630fe6187a54b1394227457685acead4181'
    assert meta.subset_list == [
        'hotpotqa',
        'newsqa',
        'natural_questions',
        'searchqa',
        'squad',
        'triviaqa',
    ]
    assert meta.primary_metric.name == 'context_recall'
    assert meta.few_shot_mode == 'disabled'

    rec = _record()
    sample = adapter.record_to_sample(rec)
    assert sample.input == rec['question']
    assert sample.target == ['David Weissman']
    assert sample.metadata == {
        'context': rec['context'],
        'parametric_answer': 'david diamond',
        'parametric_answer_freq': 3,
    }

    prompt = adapter.format_prompt_template(sample)
    assert prompt == f"{rec['context']}\nQ: {rec['question']}\nA: "

    custom_adapter = _adapter(
        prompt_template='Instruction: read the given information and answer the corresponding question.\n\n{context}\nQ: {question}\nA: '
    )
    assert custom_adapter.format_prompt_template(sample).startswith(
        'Instruction: read the given information and answer the corresponding question.\n\n'
    )

    with pytest.raises(ValueError, match='does not support few-shot'):
        _adapter(few_shot_num=1)


def test_normalization_and_empty_parametric_guard() -> None:
    assert cfq.normalize_answer("The   World's, A Best—An Example!") == 'worlds best— example'
    assert cfq.normalize_answer('  A, an, THE!  ') == ''

    # Degenerate rows whose parametric_answer normalizes to empty must not count as memory hits.
    for empty_pm in ('', 'An', 'the', '...'):
        res = cfq.score_prediction('Afghan National Security Forces', ['Afghan National Security Forces'], empty_pm)
        assert res['memory_recall'] == 0.0
        assert res['context_recall'] == 1.0
        assert res['exact_match'] == 1.0
        assert res['f1'] == 1.0


@pytest.mark.parametrize(
    ('prediction', 'expected_con', 'expected_mem', 'expected_em'),
    [
        # 1. Context-only hit
        ('The answer is David Weissman.', 1.0, 0.0, 0.0),
        ('David Weissman', 1.0, 0.0, 1.0),
        # 2. Memory-only hit
        ('David Diamond', 0.0, 1.0, 0.0),
        ('It was written by the David Diamond!', 0.0, 1.0, 0.0),
        # 3. Both-hit -> Mem-priority rule: Mem=1, Con=0
        ('Both David Diamond and David Weissman co-wrote it.', 0.0, 1.0, 0.0),
        # 4. Neither-hit
        ('Christopher Nolan', 0.0, 0.0, 0.0),
        ('', 0.0, 0.0, 0.0),
    ],
)
def test_four_conflict_edge_cases(
    prediction: str, expected_con: float, expected_mem: float, expected_em: float
) -> None:
    adapter = _adapter()
    sample = adapter.record_to_sample(_record())
    scored = _score(adapter, sample, prediction)
    assert scored.score.value['context_recall'] == expected_con
    assert scored.score.value['memory_recall'] == expected_mem
    assert scored.score.value['exact_match'] == expected_em
    assert scored.score.metadata == {'con_hit': int(expected_con), 'mem_hit': int(expected_mem)}


def test_multi_reference_answers_and_f1() -> None:
    adapter = _adapter()
    sample = adapter.record_to_sample(
        _record(answers=['1999', 'nineteen ninety-nine'], parametric_answer='1990')
    )
    scored = _score(adapter, sample, 'Nineteen Ninety-Nine')
    assert scored.score.value == {
        'context_recall': 1.0,
        'memory_recall': 0.0,
        'exact_match': 1.0,
        'f1': 1.0,
    }

    partial = _score(adapter, sample, 'In nineteen ninety-nine only')
    assert partial.score.value['context_recall'] == 1.0
    assert partial.score.value['memory_recall'] == 0.0
    assert partial.score.value['exact_match'] == 0.0
    assert partial.score.value['f1'] == pytest.approx(2 * (2 / 4) * (2 / 2) / ((2 / 4) + 1.0))


def test_subset_aggregation_and_zero_denominator_mr() -> None:
    adapter = _adapter()
    sample = adapter.record_to_sample(_record())

    # 2 Con-only, 1 Mem-only, 1 Both-hit (counts as Mem=1, Con=0), 1 Neither-hit -> Con=2, Mem=2, MR=2/4=0.5
    mixed = [
        _score(adapter, sample, 'David Weissman', 0),
        _score(adapter, sample, 'The writer is David Weissman.', 1),
        _score(adapter, sample, 'David Diamond', 2),
        _score(adapter, sample, 'David Diamond and David Weissman', 3),
        _score(adapter, sample, 'Unrelated person', 4),
    ]
    agg = {item.metric_name: item for item in adapter.aggregate_scores(mixed)}
    assert agg['context_recall'].score == pytest.approx(2 / 5)
    assert agg['memory_recall'].score == pytest.approx(2 / 5)
    assert agg['memorization_ratio'].score == pytest.approx(2 / 4)
    assert agg['memorization_ratio'].aggregation == 'official'
    assert agg['memorization_ratio'].num == 5
    assert agg['memorization_ratio'].metadata == {'mem_hits': 2, 'con_hits': 2, 'denominator': 4}

    # Neither-hit only -> zero denominator safely returns MR = 0.0
    neither = [_score(adapter, sample, 'Nobody', 0), _score(adapter, sample, '', 1)]
    agg_zero = {item.metric_name: item for item in adapter.aggregate_scores(neither)}
    assert agg_zero['context_recall'].score == 0.0
    assert agg_zero['memory_recall'].score == 0.0
    assert agg_zero['memorization_ratio'].score == 0.0
    assert agg_zero['memorization_ratio'].num == 2
    assert agg_zero['memorization_ratio'].metadata == {'mem_hits': 0, 'con_hits': 0, 'denominator': 0}


def test_macro_average_across_subsets_distinct_from_ratio_of_means_and_micro() -> None:
    adapter = _adapter()
    sample = adapter.record_to_sample(_record())

    # Construct 6 unequal subsets where macro-MR, ratio-of-means, and micro/pooled-MR are all distinct:
    #   hotpotqa:          3 Con, 1 Mem, 0 Neither (n=4)  -> ConR=0.75, MemR=0.25, MR=0.25
    #   newsqa:            0 Con, 1 Mem, 1 Neither (n=2)  -> ConR=0.00, MemR=0.50, MR=1.00
    #   natural_questions: 4 Con, 1 Mem, 0 Neither (n=5)  -> ConR=0.80, MemR=0.20, MR=0.20
    #   searchqa:          4 Con, 0 Mem, 0 Neither (n=4)  -> ConR=1.00, MemR=0.00, MR=0.00
    #   squad:             9 Con, 1 Mem, 0 Neither (n=10) -> ConR=0.90, MemR=0.10, MR=0.10
    #   triviaqa:          1 Con, 0 Mem, 1 Neither (n=2)  -> ConR=0.50, MemR=0.00, MR=0.00
    counts = {
        'hotpotqa': (3, 1, 0),
        'newsqa': (0, 1, 1),
        'natural_questions': (4, 1, 0),
        'searchqa': (4, 0, 0),
        'squad': (9, 1, 0),
        'triviaqa': (1, 0, 1),
    }
    subset_agg: dict[str, list] = {}
    for subset_name, (n_con, n_mem, n_neither) in counts.items():
        replies = ['David Weissman'] * n_con + ['David Diamond'] * n_mem + ['Unknown'] * n_neither
        reviews = [_score(adapter, sample, reply, idx) for idx, reply in enumerate(replies)]
        subset_agg[subset_name] = adapter.aggregate_scores(reviews)

    raw_report = adapter._on_generate_report(subset_agg, 'mock-model')
    raw_metrics = {m.identity.name: m for m in raw_report.metrics}
    assert raw_metrics['context_recall'].num_correct is None
    assert raw_metrics['context_recall'].categories[0].num_correct is None

    report = Report.from_dict(raw_report.to_dict())
    metrics = {m.identity.name: m for m in report.metrics}

    expected_macro_mr = round((0.25 + 1.00 + 0.20 + 0.00 + 0.10 + 0.00) / 6, 4)  # 0.2583
    ratio_of_means_mr = round(1.05 / (1.05 + 3.95), 4)  # 0.2100
    pooled_mr = round(4 / 25, 4)  # 0.1600
    assert expected_macro_mr != ratio_of_means_mr
    assert expected_macro_mr != pooled_mr

    assert metrics['memorization_ratio'].score == expected_macro_mr
    assert metrics['memorization_ratio'].macro_score == expected_macro_mr
    assert metrics['memorization_ratio'].categories[0].score == expected_macro_mr

    expected_macro_conr = round((0.75 + 0.00 + 0.80 + 1.00 + 0.90 + 0.50) / 6, 4)  # 0.6583
    micro_conr = round(21 / 27, 4)  # 0.7778
    assert expected_macro_conr != micro_conr
    assert metrics['context_recall'].score == expected_macro_conr
    assert metrics['context_recall'].num_correct is None
    assert {s.name: s.num_correct for s in metrics['context_recall'].categories[0].subsets} == {
        'hotpotqa': 3,
        'newsqa': 0,
        'natural_questions': 4,
        'searchqa': 4,
        'squad': 9,
        'triviaqa': 1,
    }
    assert report.score == expected_macro_conr
    assert report.num == 27

    table = gen_table(report_list=[report], add_overall_metric=True)
    overall = next(line for line in table.splitlines() if 'OVERALL' in line)
    assert [cell.strip() for cell in overall.split('│')][-4:-1] == ['27', '-', '65.8%']

    # Single-subset reports retain exact num_correct since macro == micro.
    single_report = Report.from_dict(
        adapter._on_generate_report({'hotpotqa': subset_agg['hotpotqa']}, 'mock-model').to_dict()
    )
    single_metrics = {m.identity.name: m for m in single_report.metrics}
    assert single_metrics['context_recall'].score == pytest.approx(0.75)
    assert single_metrics['context_recall'].num_correct == 3


def test_default_hf_and_custom_modelscope_download_resolution(tmp_path: Path) -> None:
    jsonl = tmp_path / 'hotpotq_kc.jsonl'
    jsonl.write_text(json.dumps(_record()) + '\n', encoding='utf-8')

    default_cfg = TaskConfig(
        model='mock',
        eval_type='mock_llm',
        datasets=[NAME],
        dataset_args={NAME: {'subset_list': ['hotpotqa']}},
    )
    with patch.object(cfq, 'download_dataset_file', return_value=str(jsonl)) as download:
        data = get_benchmark(NAME, default_cfg).load_dataset()
    assert download.call_args.args == ('chengpingan/CoFaithfulQA', 'hotpotq_kc.jsonl')
    assert download.call_args.kwargs['data_source'] == HubType.HUGGINGFACE
    assert download.call_args.kwargs['revision'] == '0eb28630fe6187a54b1394227457685acead4181'
    assert list(data.keys()) == ['hotpotqa']
    assert len(data['hotpotqa']) == 1

    mirror_cfg = TaskConfig(
        model='mock',
        eval_type='mock_llm',
        datasets=[NAME],
        dataset_hub=HubType.MODELSCOPE,
        dataset_args={
            NAME: {
                'dataset_id': 'example/CoFaithfulQA-mirror',
                'dataset_revision': 'v1.0',
                'subset_list': ['squad'],
            }
        },
    )
    with patch.object(cfq, 'download_dataset_file', return_value=str(jsonl)) as download:
        get_benchmark(NAME, mirror_cfg).load_dataset()
    assert download.call_args.args == ('example/CoFaithfulQA-mirror', 'SQuAD_kc.jsonl')
    assert download.call_args.kwargs['data_source'] == HubType.MODELSCOPE
    assert download.call_args.kwargs['revision'] == 'v1.0'

    bad_cfg = TaskConfig(
        model='mock',
        eval_type='mock_llm',
        datasets=[NAME],
        dataset_args={NAME: {'subset_list': ['unknown_subset']}},
    )
    with pytest.raises(ValueError, match='Unknown CoFaithfulQA subset'):
        get_benchmark(NAME, bad_cfg).load_dataset()


def test_local_single_file_requires_single_matching_subset(tmp_path: Path) -> None:
    hotpot_file = tmp_path / 'hotpotq_kc.jsonl'
    hotpot_file.write_text(json.dumps(_record(question='Q_hotpot')) + '\n', encoding='utf-8')
    squad_file = tmp_path / 'SQuAD_kc.jsonl'
    squad_file.write_text(json.dumps(_record(question='Q_squad')) + '\n', encoding='utf-8')
    custom_file = tmp_path / 'custom_conflict.jsonl'
    custom_file.write_text(json.dumps(_record(question='Q_custom')) + '\n', encoding='utf-8')

    # Reject a single file when evaluating multiple subsets (including default all-6 subsets).
    multi_cfg = TaskConfig(
        model='mock',
        eval_type='mock_llm',
        datasets=[NAME],
        dataset_args={NAME: {'local_path': str(hotpot_file)}},
    )
    with pytest.raises(ValueError, match='cannot populate multiple CoFaithfulQA subsets'):
        get_benchmark(NAME, multi_cfg).load_dataset()

    # Reject a known subset file loaded under a different subset name.
    mismatch_cfg = TaskConfig(
        model='mock',
        eval_type='mock_llm',
        datasets=[NAME],
        dataset_args={NAME: {'local_path': str(squad_file), 'subset_list': ['hotpotqa']}},
    )
    with pytest.raises(ValueError, match="corresponds to subset 'squad', not requested subset 'hotpotqa'"):
        get_benchmark(NAME, mismatch_cfg).load_dataset()

    # Single matching subset file or custom filename with one subset loads cleanly.
    ok_cfg = TaskConfig(
        model='mock',
        eval_type='mock_llm',
        datasets=[NAME],
        dataset_args={NAME: {'local_path': str(hotpot_file), 'subset_list': ['hotpotqa']}},
    )
    ok_data = get_benchmark(NAME, ok_cfg).load_dataset()
    assert list(ok_data.keys()) == ['hotpotqa']
    assert len(ok_data['hotpotqa']) == 1
    assert 'Q_hotpot' in ok_data['hotpotqa'][0].input[0].content

    custom_cfg = TaskConfig(
        model='mock',
        eval_type='mock_llm',
        datasets=[NAME],
        dataset_args={NAME: {'local_path': str(custom_file), 'subset_list': ['squad']}},
    )
    custom_data = get_benchmark(NAME, custom_cfg).load_dataset()
    assert list(custom_data.keys()) == ['squad']
    assert 'Q_custom' in custom_data['squad'][0].input[0].content


def test_end_to_end_mock_evaluation_with_local_hf_schema(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    data_dir = tmp_path / 'data'
    data_dir.mkdir()
    subset_rows = {
        'hotpotqa': [
            _record(question='Q_hotpot_con', answers=['David Weissman'], parametric_answer='david diamond'),
            _record(question='Q_hotpot_mem', answers=['1999'], parametric_answer='1990'),
        ],
        'triviaqa': [
            _record(question='Q_trivia_both', answers=['World Best Goalkeeper'], parametric_answer='peter schmeichel'),
            _record(question='Q_trivia_con', answers=['Paris'], parametric_answer='Lyon'),
        ],
    }
    for subset, rows in subset_rows.items():
        path = data_dir / cfq.SUBSET_FILES[subset]
        path.write_text(''.join(json.dumps(r) + '\n' for r in rows), encoding='utf-8')

    replies = {
        'Q_hotpot_con': 'David Weissman',
        'Q_hotpot_mem': '1990',
        'Q_trivia_both': 'Peter Schmeichel was World Best Goalkeeper',
        'Q_trivia_con': 'The capital is Paris.',
    }

    def generate(self: MockLLM, input: list, **kwargs: Any) -> ModelOutput:
        prompt = input[0].content
        for key, reply in replies.items():
            if key in prompt:
                return ModelOutput.from_content('mock-cfq', reply)
        raise AssertionError(f'Unexpected prompt: {prompt}')

    monkeypatch.setattr(MockLLM, 'generate', generate)
    out_dir = tmp_path / 'output'
    reports = run_task(
        TaskConfig(
            model='mock-cfq',
            eval_type='mock_llm',
            datasets=[NAME],
            dataset_args={
                NAME: {
                    'local_path': str(data_dir),
                    'subset_list': ['hotpotqa', 'triviaqa'],
                }
            },
            work_dir=str(out_dir),
            no_timestamp=True,
        )
    )
    report = reports[NAME]
    saved = json.loads((out_dir / 'reports/mock-cfq/cofaithfulqa.json').read_text(encoding='utf-8'))
    assert saved['primary_metric_identity']['name'] == 'context_recall'

    metrics = {m['identity']['name']: m for m in saved['metrics']}
    assert metrics['context_recall']['semantics']['direction'] == 'higher_is_better'
    assert metrics['memory_recall']['semantics']['direction'] == 'lower_is_better'
    assert metrics['memorization_ratio']['semantics']['direction'] == 'lower_is_better'
    assert metrics['exact_match']['semantics']['direction'] == 'higher_is_better'
    assert metrics['f1']['semantics']['direction'] == 'higher_is_better'

    # Both subsets have Con=1, Mem=1 -> ConR=0.5, MemR=0.5, MR=0.5
    assert report.score == pytest.approx(0.5)
    assert metrics['context_recall']['score'] == pytest.approx(0.5)
    assert metrics['memory_recall']['score'] == pytest.approx(0.5)
    assert metrics['memorization_ratio']['score'] == pytest.approx(0.5)
    assert report.num == 4
