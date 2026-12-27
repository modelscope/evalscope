"""Offline unit and end-to-end tests for the CoFaithfulQA benchmark adapter."""

import json
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
import yaml

from evalscope import TaskConfig, run_task
from evalscope.api.dataset import Sample
from evalscope.api.evaluator import TaskState
from evalscope.api.metric import SampleScore
from evalscope.api.model import ModelOutput
from evalscope.api.registry import get_benchmark
from evalscope.benchmarks.cofaithfulqa import cofaithfulqa_adapter as cfq
from evalscope.constants import HubType
from evalscope.evaluation_versioning import ResolvedBenchmarkSpec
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
    assert meta.dataset_id == 'pingan1112321/CoFaithfulQA'
    assert meta.dataset_revision == '2d1eb36dfaf5790b9e2809fc16cc79735ef6ba57'
    assert meta.hf_dataset_id == 'chengpingan/CoFaithfulQA'
    assert meta.hf_dataset_revision == '0eb28630fe6187a54b1394227457685acead4181'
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

    # Neither-hit only -> zero denominator leaves MR undefined and omitted from subset aggregates
    neither = [_score(adapter, sample, 'Nobody', 0), _score(adapter, sample, '', 1)]
    agg_zero = {item.metric_name: item for item in adapter.aggregate_scores(neither)}
    assert agg_zero['context_recall'].score == 0.0
    assert agg_zero['memory_recall'].score == 0.0
    assert agg_zero['exact_match'].score == 0.0
    assert agg_zero['f1'].score == 0.0
    assert 'memorization_ratio' not in agg_zero


def test_undefined_mr_omitted_from_macro_average_and_unavailable_when_all_undefined(tmp_path: Path) -> None:
    adapter = _adapter()
    sample = adapter.record_to_sample(_record())

    # Case 1: One NewsQA miss (undefined MR) + one NQ memory hit (MR=1.0) -> macro MR is 1.0 (100%), not 0.5 (50%).
    partial_scores = {
        'newsqa': adapter.aggregate_scores([_score(adapter, sample, 'Unrelated person', 0)]),
        'natural_questions': adapter.aggregate_scores([_score(adapter, sample, 'David Diamond', 0)]),
    }
    raw_partial = adapter._on_generate_report(partial_scores, 'mock-model')
    partial_json_str = raw_partial.to_json_str()
    assert json.dumps(json.loads(partial_json_str), allow_nan=False)
    partial_path = tmp_path / 'partial_mr.json'
    raw_partial.to_json(str(partial_path))
    partial_report = Report.from_json(str(partial_path))
    partial_metrics = {m.identity.name: m for m in partial_report.metrics}

    assert partial_metrics['memorization_ratio'].score == pytest.approx(1.0)
    assert partial_metrics['memorization_ratio'].macro_score == pytest.approx(1.0)
    assert partial_metrics['memorization_ratio'].categories[0].score == pytest.approx(1.0)
    assert [s.name for s in partial_metrics['memorization_ratio'].categories[0].subsets] == ['natural_questions']
    assert partial_metrics['memorization_ratio'].num == 1

    # All other metrics preserve both subsets ('David Diamond' shares 'david' with 'David Weissman' -> F1=0.5 on NQ).
    assert partial_metrics['context_recall'].score == pytest.approx(0.0)
    assert partial_metrics['memory_recall'].score == pytest.approx(0.5)
    assert partial_metrics['exact_match'].score == pytest.approx(0.0)
    assert partial_metrics['f1'].score == pytest.approx(0.25)
    for metric_name in ('context_recall', 'memory_recall', 'exact_match', 'f1'):
        assert {s.name for s in partial_metrics[metric_name].categories[0].subsets} == {'newsqa', 'natural_questions'}
        assert partial_metrics[metric_name].num == 2
    assert partial_report.num == 2
    assert partial_report.score == pytest.approx(0.0)
    partial_table = gen_table(report_list=[partial_report], add_overall_metric=True)
    assert 'Memorization Ratio' in partial_table
    assert '100%' in partial_table

    # Multiple defined subsets + one undefined subset -> macro MR averages only the defined subsets.
    three_subset_scores = {
        **partial_scores,
        'hotpotqa': adapter.aggregate_scores(
            [
                _score(adapter, sample, 'David Weissman', 0),
                _score(adapter, sample, 'David Weissman', 1),
                _score(adapter, sample, 'David Weissman', 2),
                _score(adapter, sample, 'David Diamond', 3),
            ]
        ),
    }
    three_report = Report.from_dict(adapter._on_generate_report(three_subset_scores, 'mock-model').to_dict())
    three_metrics = {m.identity.name: m for m in three_report.metrics}
    # Defined subsets: natural_questions (MR=1.0) and hotpotqa (MR=0.25) -> (1.0 + 0.25) / 2 = 0.625.
    assert three_metrics['memorization_ratio'].score == pytest.approx(0.625)
    assert three_metrics['memorization_ratio'].macro_score == pytest.approx(0.625)
    assert {s.name for s in three_metrics['memorization_ratio'].categories[0].subsets} == {
        'natural_questions',
        'hotpotqa',
    }
    assert three_report.num == 6

    # Case 2: No subset has Con or Mem hits -> MR is unavailable/omitted while other metrics remain intact.
    all_miss_scores = {
        'newsqa': adapter.aggregate_scores([_score(adapter, sample, 'Unrelated person', 0)]),
        'natural_questions': adapter.aggregate_scores([_score(adapter, sample, '', 0)]),
    }
    raw_none = adapter._on_generate_report(all_miss_scores, 'mock-model')
    none_json_str = raw_none.to_json_str()
    none_payload = json.loads(none_json_str)
    assert json.dumps(none_payload, allow_nan=False)
    none_path = tmp_path / 'no_mr.json'
    raw_none.to_json(str(none_path))
    none_report = Report.from_json(str(none_path))
    none_metrics = {m.identity.name: m for m in none_report.metrics}

    assert 'memorization_ratio' not in none_metrics
    assert [m['identity']['name'] for m in none_payload['metrics']] == [
        'context_recall',
        'memory_recall',
        'exact_match',
        'f1',
    ]
    assert none_report.primary_metric_identity is not None
    assert none_report.primary_metric_identity.name == 'context_recall'
    assert none_report.score == pytest.approx(0.0)
    assert none_report.num == 2
    for metric_name in ('context_recall', 'memory_recall', 'exact_match', 'f1'):
        assert none_metrics[metric_name].score == pytest.approx(0.0)
        assert {s.name for s in none_metrics[metric_name].categories[0].subsets} == {'newsqa', 'natural_questions'}

    none_table = gen_table(report_list=[none_report], add_overall_metric=True)
    assert 'Memorization Ratio' not in none_table
    assert 'Context Recall' in none_table
    assert not none_report.to_dataframe(add_overall_metric=True).empty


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


@pytest.mark.parametrize(
    ('dataset_hub', 'dataset_args', 'subset', 'expected_id', 'expected_hub', 'expected_rev'),
    [
        # Default ModelScope hub uses the pinned ModelScope dataset and revision.
        (
            HubType.MODELSCOPE,
            {},
            'hotpotqa',
            'pingan1112321/CoFaithfulQA',
            HubType.MODELSCOPE,
            '2d1eb36dfaf5790b9e2809fc16cc79735ef6ba57',
        ),
        # Default Hugging Face hub uses the independent HF dataset and pin.
        (
            HubType.HUGGINGFACE,
            {},
            'hotpotqa',
            'chengpingan/CoFaithfulQA',
            HubType.HUGGINGFACE,
            '0eb28630fe6187a54b1394227457685acead4181',
        ),
        # Explicit ModelScope overrides: id + revision, id only (clears default pin), revision only.
        (
            HubType.MODELSCOPE,
            {'dataset_id': 'example/CoFaithfulQA-mirror', 'dataset_revision': 'v1.0'},
            'squad',
            'example/CoFaithfulQA-mirror',
            HubType.MODELSCOPE,
            'v1.0',
        ),
        (
            HubType.MODELSCOPE,
            {'dataset_id': 'example/CoFaithfulQA-mirror'},
            'squad',
            'example/CoFaithfulQA-mirror',
            HubType.MODELSCOPE,
            None,
        ),
        (
            HubType.MODELSCOPE,
            {'dataset_revision': 'custom-ms-rev'},
            'newsqa',
            'pingan1112321/CoFaithfulQA',
            HubType.MODELSCOPE,
            'custom-ms-rev',
        ),
        # Explicit Hugging Face overrides: dataset_id (+ revision / without revision) and hf_dataset_* fields.
        (
            HubType.HUGGINGFACE,
            {'dataset_id': 'example/CoFaithfulQA-hf', 'dataset_revision': 'v2.0'},
            'triviaqa',
            'example/CoFaithfulQA-hf',
            HubType.HUGGINGFACE,
            'v2.0',
        ),
        (
            HubType.HUGGINGFACE,
            {'dataset_id': 'example/CoFaithfulQA-hf'},
            'triviaqa',
            'example/CoFaithfulQA-hf',
            HubType.HUGGINGFACE,
            None,
        ),
        (
            HubType.HUGGINGFACE,
            {'hf_dataset_id': 'example/CoFaithfulQA-hf-alt', 'hf_dataset_revision': 'rev-hf'},
            'searchqa',
            'example/CoFaithfulQA-hf-alt',
            HubType.HUGGINGFACE,
            'rev-hf',
        ),
        (
            HubType.HUGGINGFACE,
            {'hf_dataset_revision': 'custom-hf-rev'},
            'natural_questions',
            'chengpingan/CoFaithfulQA',
            HubType.HUGGINGFACE,
            'custom-hf-rev',
        ),
    ],
)
def test_hub_resolution_and_saved_spec_agreement(
    tmp_path: Path,
    dataset_hub: str,
    dataset_args: dict[str, Any],
    subset: str,
    expected_id: str,
    expected_hub: str,
    expected_rev: str | None,
) -> None:
    jsonl = tmp_path / cfq.SUBSET_FILES[subset]
    jsonl.write_text(json.dumps(_record()) + '\n', encoding='utf-8')

    cfg = TaskConfig(
        model='mock',
        eval_type='mock_llm',
        datasets=[NAME],
        dataset_hub=dataset_hub,
        dataset_args={NAME: {'subset_list': [subset], **dataset_args}},
    )
    adapter = get_benchmark(NAME, cfg)
    spec = ResolvedBenchmarkSpec.from_adapter(adapter, cfg)

    with patch.object(cfq, 'download_dataset_file', return_value=str(jsonl)) as download:
        data = adapter.load_dataset()

    download.assert_called_once()
    assert download.call_args.args == (expected_id, cfq.SUBSET_FILES[subset])
    assert download.call_args.kwargs['data_source'] == expected_hub
    assert download.call_args.kwargs['revision'] == expected_rev
    # Saved benchmark spec must agree with the source arguments passed to the loader.
    assert spec.dataset_id == expected_id
    assert spec.dataset_hub == expected_hub
    assert spec.dataset_revision == expected_rev
    assert list(data.keys()) == [subset]
    assert len(data[subset]) == 1


def test_local_hub_without_local_path_never_calls_remote_sdks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import huggingface_hub
    import modelscope

    def _forbid_remote(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError(f'Remote hub SDK must not be called for local hub: {args} {kwargs}')

    monkeypatch.setattr(huggingface_hub, 'hf_hub_download', _forbid_remote)
    monkeypatch.setattr(modelscope, 'dataset_file_download', _forbid_remote)

    # Run from an empty tmp directory so the default dataset_id does not exist locally.
    monkeypatch.chdir(tmp_path)
    cfg = TaskConfig(
        model='mock',
        eval_type='mock_llm',
        datasets=[NAME],
        dataset_hub=HubType.LOCAL,
        dataset_args={NAME: {'subset_list': ['hotpotqa']}},
    )
    adapter = get_benchmark(NAME, cfg)
    spec = ResolvedBenchmarkSpec.from_adapter(adapter, cfg)
    assert spec.dataset_hub == HubType.LOCAL
    assert spec.dataset_id == 'pingan1112321/CoFaithfulQA'
    assert spec.dataset_revision == '2d1eb36dfaf5790b9e2809fc16cc79735ef6ba57'

    with pytest.raises(FileNotFoundError, match='hotpotq_kc.jsonl'):
        adapter.load_dataset()

    # Local hub with an explicit local directory via dataset_id loads locally without remote SDKs.
    data_dir = tmp_path / 'local_dir'
    data_dir.mkdir()
    (data_dir / 'hotpotq_kc.jsonl').write_text(json.dumps(_record(question='Q_local_id')) + '\n', encoding='utf-8')
    local_id_cfg = TaskConfig(
        model='mock',
        eval_type='mock_llm',
        datasets=[NAME],
        dataset_hub=HubType.LOCAL,
        dataset_args={NAME: {'dataset_id': str(data_dir), 'subset_list': ['hotpotqa']}},
    )
    local_adapter = get_benchmark(NAME, local_id_cfg)
    local_spec = ResolvedBenchmarkSpec.from_adapter(local_adapter, local_id_cfg)
    assert local_spec.dataset_hub == HubType.LOCAL
    assert local_spec.dataset_id == str(data_dir)
    assert local_spec.dataset_revision is None
    loaded = local_adapter.load_dataset()
    assert len(loaded['hotpotqa']) == 1
    assert 'Q_local_id' in loaded['hotpotqa'][0].input[0].content

    # Non-existent local_path also stays local even under the default ModelScope hub.
    missing_cfg = TaskConfig(
        model='mock',
        eval_type='mock_llm',
        datasets=[NAME],
        dataset_args={NAME: {'local_path': str(tmp_path / 'missing_dir'), 'subset_list': ['hotpotqa']}},
    )
    with pytest.raises(FileNotFoundError, match='hotpotq_kc.jsonl'):
        get_benchmark(NAME, missing_cfg).load_dataset()

    # Unknown subset is rejected before any hub call.
    bad_cfg = TaskConfig(
        model='mock',
        eval_type='mock_llm',
        datasets=[NAME],
        dataset_args={NAME: {'subset_list': ['unknown_subset']}},
    )
    with pytest.raises(ValueError, match='Unknown CoFaithfulQA subset'):
        get_benchmark(NAME, bad_cfg).load_dataset()


@pytest.mark.parametrize(
    ('dataset_hub', 'expected_id', 'expected_rev'),
    [
        (HubType.MODELSCOPE, 'pingan1112321/CoFaithfulQA', '2d1eb36dfaf5790b9e2809fc16cc79735ef6ba57'),
        (HubType.HUGGINGFACE, 'chengpingan/CoFaithfulQA', '0eb28630fe6187a54b1394227457685acead4181'),
    ],
)
def test_saved_task_config_spec_agrees_with_loader_for_default_hubs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    dataset_hub: str,
    expected_id: str,
    expected_rev: str,
) -> None:
    jsonl = tmp_path / 'hotpotq_kc.jsonl'
    jsonl.write_text(json.dumps(_record()) + '\n', encoding='utf-8')
    monkeypatch.setattr(MockLLM, 'generate', lambda self, input, **kwargs: ModelOutput.from_content('mock', 'David Weissman'))

    out_dir = tmp_path / f'out_{dataset_hub}'
    with patch.object(cfq, 'download_dataset_file', return_value=str(jsonl)) as download:
        run_task(
            TaskConfig(
                model='mock',
                eval_type='mock_llm',
                datasets=[NAME],
                dataset_hub=dataset_hub,
                dataset_args={NAME: {'subset_list': ['hotpotqa']}},
                work_dir=str(out_dir),
                no_timestamp=True,
                collect_perf=False,
            )
        )

    saved_cfg = yaml.safe_load((out_dir / 'configs/task_config.yaml').read_text(encoding='utf-8'))
    saved_spec = saved_cfg['resolved_benchmarks'][NAME]
    assert saved_spec['dataset_hub'] == dataset_hub
    assert saved_spec['dataset_id'] == expected_id
    assert saved_spec['dataset_revision'] == expected_rev
    assert download.call_args.args == (saved_spec['dataset_id'], 'hotpotq_kc.jsonl')
    assert download.call_args.kwargs['data_source'] == saved_spec['dataset_hub']
    assert download.call_args.kwargs['revision'] == saved_spec['dataset_revision']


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


def test_end_to_end_mock_evaluation_with_undefined_mr_cases(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    data_dir = tmp_path / 'data'
    data_dir.mkdir()
    subset_rows = {
        'newsqa': [_record(question='Q_newsqa', answers=['David Weissman'], parametric_answer='david diamond')],
        'natural_questions': [_record(question='Q_nq', answers=['1999'], parametric_answer='1990')],
    }
    for subset, rows in subset_rows.items():
        path = data_dir / cfq.SUBSET_FILES[subset]
        path.write_text(''.join(json.dumps(r) + '\n' for r in rows), encoding='utf-8')

    # Case 1: NewsQA miss + NQ memory hit -> MR=1.0 (100%) on NQ only; other metrics keep both subsets.
    def generate_partial(self: MockLLM, input: list, **kwargs: Any) -> ModelOutput:
        prompt = input[0].content
        if 'Q_nq' in prompt:
            return ModelOutput.from_content('mock-cfq', '1990')
        return ModelOutput.from_content('mock-cfq', 'Unrelated answer')

    monkeypatch.setattr(MockLLM, 'generate', generate_partial)
    out_partial = tmp_path / 'out_partial'
    partial_reports = run_task(
        TaskConfig(
            model='mock-cfq',
            eval_type='mock_llm',
            datasets=[NAME],
            dataset_hub=HubType.LOCAL,
            dataset_args={NAME: {'local_path': str(data_dir), 'subset_list': ['newsqa', 'natural_questions']}},
            work_dir=str(out_partial),
            no_timestamp=True,
            collect_perf=False,
        )
    )
    partial_saved = json.loads((out_partial / 'reports/mock-cfq/cofaithfulqa.json').read_text(encoding='utf-8'))
    partial_cfg = yaml.safe_load((out_partial / 'configs/task_config.yaml').read_text(encoding='utf-8'))
    assert partial_cfg['resolved_benchmarks'][NAME]['dataset_hub'] == HubType.LOCAL
    assert partial_cfg['resolved_benchmarks'][NAME]['dataset_id'] == str(data_dir)
    assert partial_cfg['resolved_benchmarks'][NAME]['dataset_revision'] is None
    partial_metrics = {m['identity']['name']: m for m in partial_saved['metrics']}
    assert partial_metrics['memorization_ratio']['score'] == pytest.approx(1.0)
    assert [s['name'] for s in partial_metrics['memorization_ratio']['categories'][0]['subsets']] == [
        'natural_questions'
    ]
    assert partial_metrics['context_recall']['score'] == pytest.approx(0.0)
    assert partial_metrics['memory_recall']['score'] == pytest.approx(0.5)
    assert partial_reports[NAME].num == 2
    assert (out_partial / 'reports/report.html').is_file()

    # Case 2: All misses across both subsets -> MR unavailable/omitted cleanly while other metrics remain.
    monkeypatch.setattr(
        MockLLM, 'generate', lambda self, input, **kwargs: ModelOutput.from_content('mock-cfq', 'Unrelated answer')
    )
    out_none = tmp_path / 'out_none'
    none_reports = run_task(
        TaskConfig(
            model='mock-cfq',
            eval_type='mock_llm',
            datasets=[NAME],
            dataset_hub=HubType.LOCAL,
            dataset_args={NAME: {'local_path': str(data_dir), 'subset_list': ['newsqa', 'natural_questions']}},
            work_dir=str(out_none),
            no_timestamp=True,
            collect_perf=False,
        )
    )
    none_saved = json.loads((out_none / 'reports/mock-cfq/cofaithfulqa.json').read_text(encoding='utf-8'))
    none_metrics = {m['identity']['name']: m for m in none_saved['metrics']}
    assert 'memorization_ratio' not in none_metrics
    assert set(none_metrics) == {'context_recall', 'memory_recall', 'exact_match', 'f1'}
    assert none_saved['primary_metric_identity']['name'] == 'context_recall'
    assert none_reports[NAME].score == pytest.approx(0.0)
    assert none_reports[NAME].num == 2
    assert (out_none / 'reports/report.html').is_file()
