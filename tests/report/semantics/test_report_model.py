from typing import Dict, List, Optional, Type

import pandas as pd
import pytest
from pydantic import ValidationError

from evalscope.api.judge import summarize_judge_runs
from evalscope.api.metric import Aggregator, AggScore, JudgeSummary, SampleScore, Score
from evalscope.api.metric.semantics import MetricIdentity, MetricKind, MetricSelector
from evalscope.constants import ScoreStatus
from evalscope.metrics.aggregators import MeanPassAtK, MeanPassHatK, MeanVoteAtK
from evalscope.metrics.semantics.catalog import LEGACY_METRIC_MIGRATIONS
from evalscope.metrics.semantics.entry import MetricEntry
from evalscope.metrics.semantics.migration import migrate_legacy_report_identity
from evalscope.report.generator import ReportGenerator
from evalscope.report.report import Category, Metric, Report, Subset


class _StubAdapter:

    def __init__(self, name: str, selector: Optional[MetricSelector] = None) -> None:
        self.name = name
        self.primary_metric = selector
        self.category_map = {}
        self.description = ''
        self.pretty_name = name


def _scores() -> Dict[str, List[AggScore]]:
    return {
        'test': [
            AggScore(score=0.8, metric_name='f1', aggregation='mean', num=10),
            AggScore(score=0.75, metric_name='precision', aggregation='mean', num=10),
        ]
    }


def _report() -> Report:
    return ReportGenerator.generate_report(
        _scores(),
        'model',
        _StubAdapter('conll2003', MetricSelector(name='f1', aggregation='mean')),
    )


def test_generator_groups_by_identity_and_selects_primary() -> None:
    report = _report()
    assert [metric.identity.name for metric in report.metrics] == ['f1', 'precision']
    assert report.primary_metric_identity == MetricIdentity(name='f1', aggregation='mean')
    assert all(metric.semantics.kind is MetricKind.QUALITY for metric in report.metrics)


@pytest.mark.parametrize('aggregator_cls', [MeanPassAtK, MeanVoteAtK, MeanPassHatK])
def test_mean_and_k_aggregators_default_report_primary_to_mean(aggregator_cls: Type[Aggregator]) -> None:
    scores = [
        SampleScore(
            score=Score(value={'accuracy': value}, extracted_prediction=str(index)),
            sample_id=f'sample-{index}',
            group_id='group',
            generation_index=index,
        ) for index, value in enumerate([1.0, 0.0])
    ]

    aggregates = aggregator_cls()(scores)
    report = ReportGenerator.generate_report({'test': aggregates}, 'model', _StubAdapter('gsm8k'))

    assert len(aggregates) == 3
    assert report.primary_metric_identity == MetricIdentity(name='accuracy', aggregation='mean')
    assert report.score == 0.5


def test_generator_preserves_scores() -> None:
    report = _report()
    assert [metric.score for metric in report.metrics] == [0.8, 0.75]


def test_report_to_dataframe_can_exclude_all_aggregate_subsets() -> None:
    report = _report()
    for metric in report.metrics:
        for category in metric.categories:
            for subset in category.subsets:
                subset.is_aggregate = True

    reloaded = Report.from_dict(report.to_dict())
    assert reloaded.to_dataframe().empty
    included = reloaded.to_dataframe(include_aggregate=True)
    assert included['Subset'].tolist() == ['test', 'test']
    assert included['Score'].tolist() == [0.8, 0.75]


def test_collection_report_keeps_mixed_metrics_without_primary() -> None:
    report = ReportGenerator.gen_collection_report(
        pd.DataFrame([
            {
                'metric': 'accuracy',
                'categories': 'default',
                'dataset_name': 'gsm8k',
                'subset_name': 'test',
                'score': 0.8,
            },
            {
                'metric': 'f1',
                'categories': 'default',
                'dataset_name': 'conll2003',
                'subset_name': 'test',
                'score': 0.7,
            },
        ]),
        'data_collection',
        'model',
    )

    assert [metric.identity.name for metric in report.metrics] == ['accuracy', 'f1']
    assert all(metric.semantics.kind is MetricKind.QUALITY for metric in report.metrics)
    assert report.primary_metric is None
    assert report.primary_metric_identity is None
    assert report.score is None
    assert report.primary_metric_unavailable_reason == (
        'The collection contains multiple scored metrics, so no single primary metric is selected.'
    )
    assert Report.from_dict(report.to_dict()).primary_metric_unavailable_reason == report.primary_metric_unavailable_reason


def test_report_score_comes_only_from_the_primary_metric() -> None:
    report = _report()
    assert report.score == 0.8

    collection = ReportGenerator.gen_collection_report(
        pd.DataFrame([
            {
                'metric': 'accuracy',
                'categories': 'default',
                'dataset_name': 'gsm8k',
                'subset_name': 'test',
                'score': 0.6,
            }
        ]),
        'data_collection',
        'model',
    )
    assert collection.score == 0.6
    # A report with no metric produced no score; it did not score zero.
    assert Report().score is None
    assert 'score' not in report.to_dict()


def test_score_is_absent_rather_than_taken_from_a_diagnostic_metric() -> None:
    """Falling back to the first metric would present a token count as the run's score."""
    report = ReportGenerator.generate_report(
        {
            'test': [
                AggScore(score=7.0, metric_name='no_answer_num', aggregation='mean', num=10),
                AggScore(score=0.9, metric_name='yes_ratio', aggregation='mean', num=10),
            ]
        },
        'model',
        _StubAdapter('diagnostics_only'),
    )

    assert [metric.identity.name for metric in report.metrics] == ['no_answer_num', 'yes_ratio']
    assert report.primary_metric is None
    assert report.score is None
    assert report.num == 10


def test_num_counts_one_metric_even_without_a_resolved_primary() -> None:
    """A report whose primary metric cannot be resolved still reports its real sample count.

    Counting one metric is what avoids double-counting a shared sample set; that holds for any
    single metric, so dropping the primary must not turn the sample count into zero.
    """
    report = _report()
    assert report.num == 10

    report.primary_metric_identity = None
    assert report.primary_metric is None
    assert report.num == 10


@pytest.mark.parametrize(('primary', 'expected'), [(None, 13), ('f1', 13), ('recall', 23)])
def test_num_counts_disjoint_subsets_without_recounting_shared_metrics(primary: Optional[str], expected: int) -> None:
    report = _report()
    report.metrics[0].identity = MetricIdentity(name='f1', aggregation='mean', dimensions={'subset': 'left'})
    report.metrics[1] = Metric(
        identity=MetricIdentity(name='precision', aggregation='mean', dimensions={'subset': 'right'}),
        semantics=report.metrics[1].semantics,
        categories=[Category(name='default', subsets=[
            Subset(name='right', score=0.5, num=3),
            Subset(name='OVERALL', score=0.5, num=3, is_aggregate=True),
        ])],
    )
    report.metrics.append(Metric(
        identity=MetricIdentity(name='recall', aggregation='mean', dimensions={'subset': 'left'}),
        semantics=report.metrics[0].semantics,
        categories=[Category(name='default', subsets=[Subset(name='left', score=0.5, num=20)])],
    ))
    report.primary_metric_identity = next((metric.identity for metric in report.metrics if metric.identity.name == primary), None)

    assert report.num == expected
    assert Report.from_dict(report.to_dict()).num == expected


def test_num_does_not_add_derived_subsets_from_other_metrics() -> None:
    report = _report()
    report.metrics[1].categories = [Category(name='derived', subsets=[Subset(name='language', score=0.5, num=10)])]

    assert report.num == 10
    assert Report.from_dict(report.to_dict()).num == 10


def test_num_keeps_boolean_and_numeric_cohorts_distinct() -> None:
    report = _report()
    report.metrics[0].identity = MetricIdentity(name='f1', aggregation='mean', dimensions={'subset': False})
    report.metrics[1].identity = MetricIdentity(name='precision', aggregation='mean', dimensions={'subset': 0})
    report.primary_metric_identity = None

    assert report.num == 20
    assert Report.from_dict(report.to_dict()).num == 20


def test_explicit_metric_total_survives_category_rounding_and_round_trip() -> None:
    report = _report()
    original = report.metrics[0]
    metric = Metric(
        identity=original.identity,
        semantics=original.semantics,
        score=0.50004372540446,
        categories=[Category(name='default', subsets=[Subset(name='test', score=0.5001, num=11435)])],
    )
    report.metrics[0] = metric

    assert report.score == 0.5
    assert metric.categories[0].score == 0.5001
    assert Report.from_dict(report.to_dict()).score == 0.5
    derived = Metric(identity=metric.identity, semantics=metric.semantics, categories=metric.categories)
    assert derived.score == 0.5001


def test_missing_declared_primary_is_reported_without_substituting_a_score() -> None:
    report = ReportGenerator.generate_report(
        {'test': [AggScore(score=1.0, metric_name='error_acc', aggregation='identity', num=1)]},
        'model',
        _StubAdapter('process_bench', MetricSelector(name='simple_f1_score')),
    )

    assert report.primary_metric is None
    assert report.primary_metric_identity is None
    assert report.score is None
    assert report.primary_metric_unavailable_reason is not None
    assert 'simple_f1_score' in report.primary_metric_unavailable_reason
    assert report.num == 1


def test_v2_serialization_contains_no_v1_metric_fields() -> None:
    data = _report().to_dict()
    assert data['schema_version'] == 2
    assert 'score' not in data
    assert 'primary_metric_name' not in data
    assert data['primary_metric_identity']['name'] == 'f1'
    for metric in data['metrics']:
        assert set(('name', 'semantic_id')).isdisjoint(metric)
        assert set(('identity', 'semantics')).issubset(metric)


def test_subset_diagnostics_round_trip_with_standard_serialization() -> None:
    report = _report()
    subset = report.metrics[0].categories[0].subsets[0]

    serialized = report.to_dict()['metrics'][0]['categories'][0]['subsets'][0]
    assert serialized['metadata'] is None
    assert serialized['is_aggregate'] is False

    subset.metadata = {'risk_coverage': []}
    subset.is_aggregate = True
    serialized = report.to_dict()['metrics'][0]['categories'][0]['subsets'][0]
    assert serialized['metadata'] == {'risk_coverage': []}
    assert serialized['is_aggregate'] is True
    restored = Report.from_dict(report.to_dict()).metrics[0].categories[0].subsets[0]
    assert restored == subset


def test_report_persists_first_class_judge_summary() -> None:
    report = _report()
    report.judge_summary = JudgeSummary(status=ScoreStatus.DEGRADED, scored=8, total=10, coverage=0.8)

    assert report.to_dict()['judge_summary']['coverage'] == 0.8


def test_run_judge_summary_keeps_unavailable_samples_out_of_scores() -> None:
    usable = SampleScore(score=Score(judge_summary=JudgeSummary(
        status=ScoreStatus.SUCCESS,
        scored=1,
        total=1,
        coverage=1.0,
        judge_models=['primary'],
        valid_observations=1,
        total_observations=1,
    )))
    unavailable = SampleScore(score=Score(judge_summary=JudgeSummary(
        status=ScoreStatus.EXCLUDED,
        scored=0,
        total=1,
        coverage=0.0,
        judge_models=['primary'],
        total_observations=1,
        failures={'parse_error': 1},
    )))

    summary = summarize_judge_runs([[usable, unavailable]])

    assert summary.status is ScoreStatus.DEGRADED
    assert (summary.scored, summary.total, summary.coverage) == (1, 2, 0.5)
    assert summary.failures == {'parse_error': 1}


def test_run_judge_summary_preserves_degradation_and_rolls_up_disagreement() -> None:
    degraded = SampleScore(score=Score(judge_summary=JudgeSummary(
        status=ScoreStatus.DEGRADED,
        scored=1,
        total=1,
        coverage=1.0,
        disagreement={
            'numeric': {'all_observations': {'acc': {'std': 0.2, 'range': 0.5}}},
            'categorical': {'pair': {'agreement_ratio': 0.5, 'vote_entropy': 1.0}},
            'position_consistency': 0.5,
            'swap_flip_count': 1,
        },
    )))

    summary = summarize_judge_runs([[degraded]])

    assert summary.status is ScoreStatus.DEGRADED
    assert summary.disagreement['numeric']['acc'] == {'mean_std': 0.2, 'max_range': 0.5, 'samples': 1}
    assert summary.disagreement['position_consistency']['swap_flip_count'] == 1


def test_v2_round_trip_uses_persisted_semantics_without_resolution() -> None:
    original = _report()
    restored = Report.from_dict(original.to_dict())
    assert restored == original


def test_persisted_v2_role_contract_migrates_on_read_only() -> None:
    data = _report().to_dict()
    data['primary_metric_identity'] = None
    for metric in data['metrics']:
        semantics = metric['semantics']
        semantics['role'] = 'primary' if metric['identity']['name'] == 'f1' else 'auxiliary'
        semantics['contract_version'] = 1
        semantics.pop('kind')

    report = Report.from_dict(data)

    assert report.primary_metric_identity == MetricIdentity(name='f1', aggregation='mean')
    assert all(metric.semantics.kind is MetricKind.QUALITY for metric in report.metrics)
    for metric in report.to_dict()['metrics']:
        assert 'role' not in metric['semantics']
        assert 'contract_version' not in metric['semantics']


def test_transitional_v1_fields_migrate_to_current_report_shape() -> None:
    report = Report.from_dict({
        'dataset_name': 'general_mcq',
        'metric_schema_version': 1,
        'primary_metric_name': 'mean_acc',
        'metrics': [{
            'name': 'mean_acc',
            'semantic_id': 'quality.accuracy.ratio',
            'score': 0.8,
            'categories': [],
        }],
    })

    assert report.primary_metric_identity == MetricIdentity(name='accuracy', aggregation='mean')
    metric = report.metrics[0]
    assert metric.semantics.semantic_id == 'quality.accuracy.ratio'
    assert 'semantic_id' not in report.to_dict()['metrics'][0]
    assert 'metric_schema_version' not in report.to_dict()
    assert 'primary_metric_name' not in report.to_dict()


@pytest.mark.parametrize('metric_name', ['accuracy', 'f1', 'precision', 'exact_match', 'pass_rate'])
def test_v1_canonical_primary_is_resolved_before_validation(metric_name: str) -> None:
    report = Report.from_dict({
        'dataset_name': 'legacy_primary_probe',
        'primary_metric_name': metric_name,
        'metrics': [{'name': metric_name, 'score': 0.8, 'categories': []}],
    })

    assert report.score == 0.8
    assert report.primary_metric_identity == MetricIdentity(name=metric_name, aggregation='identity')
    assert report.metrics[0].semantics.kind is MetricKind.QUALITY
    assert Report.from_dict(report.to_dict()) == report


def test_v1_diagnostic_override_discards_the_legacy_primary() -> None:
    report = Report.from_dict({
        'dataset_name': 'job_bench',
        'primary_metric_name': 'total_score',
        'metrics': [{'name': 'total_score', 'score': 7.0, 'categories': []}],
    })

    assert report.metrics[0].score == 7.0
    assert report.metrics[0].semantics.kind is MetricKind.DIAGNOSTIC
    assert report.primary_metric_identity is None
    assert report.score is None
    assert Report.from_dict(report.to_dict()) == report


def test_v1_report_migrates_without_changing_values() -> None:
    report = Report.from_dict({
        'dataset_name': 'conll2003',
        'score': 0.8,
        'metrics': [{
            'name': 'mean_f1_score',
            'score': 0.8,
            'categories': [],
        }],
    })
    assert report.metrics[0].score == 0.8
    assert report.metrics[0].identity == MetricIdentity(name='f1', aggregation='mean')
    assert report.metrics[0].semantics.kind is MetricKind.QUALITY
    assert report.primary_metric_identity == report.metrics[0].identity
    assert 'name' not in report.to_dict()['metrics'][0]


@pytest.mark.parametrize(('num', 'primary'), [(0, None), (4, 'accuracy')])
def test_v1_report_withholds_a_primary_metric_with_no_scored_samples(num: int, primary: Optional[str]) -> None:
    """A stored v1 report keeps its num=0 rows, but their 0.0 placeholder is not read back as a score."""
    report = Report.from_dict({
        'dataset_name': 'legacy_status_probe',
        'metrics': [{
            'name': 'mean_acc',
            'num': num,
            'score': 0.0,
            'categories': [{
                'name': ['default'],
                'num': num,
                'score': 0.0,
                'subsets': [{'name': 'test', 'num': num, 'score': 0.0}],
            }],
        }],
    })

    assert report.metrics[0].num == num
    if primary is None:
        assert report.primary_metric_identity is None
        assert report.score is None
        assert report.primary_metric_unavailable_reason == (
            f'No sample was scored for the primary metric {report.metrics[0].identity.key}.'
        )
    else:
        assert report.primary_metric_identity.name == primary
        assert report.score == 0.0
        assert report.primary_metric_unavailable_reason is None
    assert Report.from_dict(report.to_dict()) == report


@pytest.mark.parametrize(('legacy_name', 'entry'), sorted(LEGACY_METRIC_MIGRATIONS.items()))
def test_every_legacy_manifest_entry_keeps_its_declared_semantics(legacy_name: str, entry: MetricEntry) -> None:
    report = Report.from_dict({
        'dataset_name': 'legacy_manifest_test',
        'metrics': [{
            'name': legacy_name,
            'score': 0.73,
            'categories': [],
        }],
    })

    metric = report.metrics[0]
    expected = entry.resolve(metric.identity.name)
    assert metric.identity == migrate_legacy_report_identity(legacy_name, 'legacy_manifest_test')
    assert metric.semantics == expected
    expected_primary = None if expected.kind is MetricKind.DIAGNOSTIC else metric.identity
    assert report.primary_metric_identity == expected_primary


def test_legacy_vqa_score_keeps_unbounded_model_score_semantics() -> None:
    report = Report.from_dict({
        'dataset_name': 'genai_bench',
        'metrics': [{
            'name': 'VQAScore',
            'score': 0.73,
            'categories': [],
        }],
    })

    metric = report.metrics[0]
    assert metric.identity == MetricIdentity(name='vqa_model_score', aggregation='identity')
    assert metric.score == 0.73
    assert metric.semantics.semantic_id == 'quality.model_score.unbounded'
    assert metric.semantics.value_range is None
    assert metric.semantics.kind is MetricKind.QUALITY
    assert report.primary_metric_identity == metric.identity


def test_legacy_and_v2_error_rate_keep_distinct_semantics() -> None:
    legacy_report = Report.from_dict({
        'dataset_name': 'legacy_parser',
        'metrics': [{
            'name': 'error_rate',
            'score': 0.2,
            'categories': [],
        }],
    })
    current_report = ReportGenerator.generate_report(
        {'test': [AggScore(score=0.2, metric_name='error_rate', aggregation='mean', num=1)]},
        'model',
        _StubAdapter('current_benchmark'),
    )

    assert legacy_report.metrics[0].semantics.semantic_id == 'diagnostic.parse_status.ratio'
    assert legacy_report.metrics[0].semantics.kind is MetricKind.DIAGNOSTIC
    assert current_report.metrics[0].semantics.semantic_id == 'quality.error_rate.ratio'
    assert current_report.metrics[0].semantics.kind is MetricKind.QUALITY
    assert current_report.primary_metric_identity == current_report.metrics[0].identity


def test_unknown_legacy_metric_is_preserved_as_diagnostic() -> None:
    report = Report.from_dict({
        'dataset_name': 'third_party',
        'metrics': [{
            'name': 'vendor_metric',
            'score': 3.5,
            'categories': [],
        }],
    })
    metric = report.metrics[0]
    assert metric.legacy_name == 'vendor_metric'
    assert metric.score == 3.5
    assert metric.semantics.kind is MetricKind.DIAGNOSTIC
    assert report.primary_metric is None


def test_unknown_noncanonical_legacy_name_uses_isolated_diagnostic_identity() -> None:
    report = Report.from_dict({
        'dataset_name': 'third_party',
        'metrics': [{
            'name': 'Vendor Metric @ 1',
            'score': 3.5,
            'categories': [],
        }],
    })

    metric = report.metrics[0]
    assert metric.identity == MetricIdentity(
        name='legacy_metric', aggregation='identity', dimensions={'original_name': 'Vendor Metric @ 1'}
    )
    assert metric.legacy_name == 'Vendor Metric @ 1'
    assert metric.semantics.kind is MetricKind.DIAGNOSTIC


def test_unknown_valid_third_party_identity_can_be_written_as_diagnostic() -> None:
    report = ReportGenerator.generate_report(
        {'test': [AggScore(score=3.5, metric_name='vendor_metric', aggregation='mean', num=1)]},
        'model',
        _StubAdapter('third_party'),
    )
    assert report.metrics[0].identity.name == 'vendor_metric'
    assert report.metrics[0].semantics.kind is MetricKind.DIAGNOSTIC
    assert report.primary_metric_identity is None


def test_multi_scored_report_without_selector_fails() -> None:
    with pytest.raises(ValueError, match='declare BenchmarkMeta.primary_metric'):
        ReportGenerator.generate_report(_scores(), 'model', _StubAdapter('conll2003'))


def test_fresh_report_rejects_a_diagnostic_primary() -> None:
    with pytest.raises(ValueError, match='matched diagnostic identity'):
        ReportGenerator.generate_report(
            {'test': [
                AggScore(score=0.8, metric_name='accuracy', aggregation='mean', num=1),
                AggScore(score=7.0, metric_name='no_answer_num', aggregation='mean', num=1),
            ]},
            'model',
            _StubAdapter('benchmark', MetricSelector(name='no_answer_num')),
        )


def test_selector_must_match_exactly_one_identity() -> None:
    scores = {
        'test': [
            AggScore(
                score=0.8,
                metric_name='accuracy',
                aggregation='mean',
                dimensions={'scope': 'a'},
                num=1,
            ),
            AggScore(
                score=0.9,
                metric_name='accuracy',
                aggregation='mean',
                dimensions={'scope': 'b'},
                num=1,
            ),
        ]
    }
    with pytest.raises(ValueError, match='matched 2 identities'):
        ReportGenerator.generate_report(scores, 'model', _StubAdapter('benchmark', MetricSelector(name='accuracy')))


def test_legacy_humaneval_report_recovers_structured_primary_from_metadata() -> None:
    report = Report.from_dict({
        'dataset_name': 'humaneval',
        'metrics': [
            {
                'name': 'mean_acc',
                'score': 0.5,
                'categories': [],
            },
            {
                'name': 'mean_acc_pass@1',
                'score': 0.75,
                'categories': [],
            },
        ],
    })

    assert report.primary_metric_identity == MetricIdentity(
        name='accuracy', aggregation='pass_at_k', dimensions={'k': 1}
    )


def test_legacy_general_qa_report_recovers_rouge_primary_from_metadata() -> None:
    report = Report.from_dict({
        'dataset_name': 'general_qa',
        'metrics': [
            {
                'name': 'Rouge-1-R',
                'score': 0.7,
                'categories': [],
            },
            {
                'name': 'Rouge-L-R',
                'score': 0.8,
                'categories': [],
            },
        ],
    })

    assert report.primary_metric_identity == MetricIdentity(
        name='rouge', aggregation='mean', dimensions={
            'statistic': 'recall',
            'variant': 'l'
        }
    )


def test_agg_score_keeps_deprecated_aggregation_name_compatibility() -> None:
    with pytest.warns(DeprecationWarning, match='aggregation_name'):
        score = AggScore(score=1.0, metric_name='accuracy', aggregation_name='mean')
    with pytest.warns(DeprecationWarning, match='aggregation_name'):
        assert score.aggregation_name == 'mean'

    assert AggScore(score=1.0, metric_name='accuracy').aggregation == 'identity'


@pytest.mark.parametrize(
    ('metric_name', 'expected'),
    [
        ('MyCustomMetric', MetricIdentity(name='my_custom_metric', aggregation='mean')),
        ('weird.metric', MetricIdentity(name='weird_metric', aggregation='mean')),
        ('Third Party Score', MetricIdentity(name='third_party_score', aggregation='mean')),
    ],
)
def test_agg_score_degrades_unknown_non_canonical_names(metric_name: str, expected: MetricIdentity) -> None:
    """A third-party metric name must be usable, not fatal.

    Raising here would abort the whole run for any adapter that spells a metric in CamelCase, and
    would make the resolver's diagnostic degradation unreachable for exactly those metrics.
    """
    score = AggScore(score=0.5, metric_name=metric_name, aggregation='mean')

    assert score.identity == expected


@pytest.mark.parametrize(
    ('metric_name', 'canonical_name'),
    [
        ('acc', 'accuracy'),
        ('ACC', 'accuracy'),
        ('bertscore', 'bert_score'),
        ('f1_score', 'f1'),
        ('F1', 'f1'),
        ('em', 'exact_match'),
    ],
)
def test_agg_score_accepts_only_safe_producer_aliases(metric_name: str, canonical_name: str) -> None:
    score = AggScore(score=0.5, metric_name=metric_name, aggregation='mean')

    assert score.identity == MetricIdentity(name=canonical_name, aggregation='mean')


@pytest.mark.parametrize('metric_name', ['', '123', '!!!'])
def test_agg_score_keeps_unnormalizable_names_reportable(metric_name: str) -> None:
    """Nothing snake-caseable left: the value stays reportable and keeps its original spelling."""
    score = AggScore(score=0.5, metric_name=metric_name, aggregation='mean')

    assert score.identity == MetricIdentity(
        name='legacy_metric', aggregation='mean', dimensions={'original_name': metric_name}
    )


@pytest.mark.parametrize('metric_name', ['score', 'overall', 'total_score'])
def test_agg_score_isolates_forbidden_ambiguous_names(metric_name: str) -> None:
    score = AggScore(score=1.0, metric_name=metric_name, aggregation='mean')

    assert score.identity == MetricIdentity(
        name='legacy_metric', aggregation='mean', dimensions={'original_name': metric_name}
    )


@pytest.mark.parametrize('metric_name', ['gpt_score', 'avg_score'])
def test_agg_score_does_not_reinterpret_valid_ambiguous_names(metric_name: str) -> None:
    score = AggScore(score=1.0, metric_name=metric_name, aggregation='mean')

    assert score.identity == MetricIdentity(name=metric_name, aggregation='mean')


@pytest.mark.parametrize(
    'fields',
    [
        {
            'aggregation': '!!!'
        },
        {
            'aggregation': 'mean', 'dimensions': {
                'Invalid Key': 1
            }
        },
    ],
)
def test_agg_score_rejects_invalid_explicit_structure(fields) -> None:
    with pytest.raises(ValidationError):
        AggScore(score=1.0, metric_name='accuracy', **fields)


def test_agg_score_structures_overlap_metric_syntax_for_primary_selection() -> None:
    bleu = AggScore(score=0.5, metric_name='bleu-4', aggregation='mean', num=1)
    rouge = AggScore(score=0.5, metric_name='Rouge-L-R', aggregation='mean', num=1)

    assert bleu.identity == MetricIdentity(name='bleu', aggregation='mean', dimensions={'ngram': 4})
    assert rouge.identity == MetricIdentity(
        name='rouge', aggregation='mean', dimensions={'statistic': 'recall', 'variant': 'l'}
    )

    report = ReportGenerator.generate_report(
        {'test': [bleu, rouge]},
        'model',
        _StubAdapter(
            'general_qa',
            MetricSelector(name='rouge', aggregation='mean', dimensions={'statistic': 'recall', 'variant': 'l'}),
        ),
    )

    assert report.primary_metric_identity == rouge.identity


def test_category_skips_subsets_without_scored_samples() -> None:
    category = Category(
        name='math',
        subsets=[
            Subset(name='algebra', score=0.8, num=10, num_correct=8),
            Subset(name='geometry', score=0.0, num=0),
        ],
    )
    # The empty subset has no score, so it neither halves macro_score nor hides num_correct.
    assert (category.score, category.macro_score, category.num, category.num_correct) == (0.8, 0.8, 10, 8)
    assert Category(name='empty', subsets=[Subset(name='a', score=0.0, num=0)]).macro_score == 0.0


def test_collection_report_ignores_a_subset_whose_scores_are_all_null() -> None:
    rows = [
        {'metric': 'accuracy', 'categories': 'default', 'dataset_name': 'gsm8k', 'subset_name': 'test', 'score': score}
        for score in (1.0, 0.0, 1.0)
    ]
    rows += [
        {'metric': 'accuracy', 'categories': 'default', 'dataset_name': 'math', 'subset_name': 'test', 'score': None}
    ] * 2
    report = ReportGenerator.gen_collection_report(pd.DataFrame(rows), 'data_collection', 'model')

    metric = report.metrics[0]
    assert (metric.score, metric.macro_score, metric.num) == (0.6667, 0.6667, 3)
    assert report.score == 0.6667


def test_collection_report_withholds_a_primary_metric_with_no_scored_samples() -> None:
    rows = [
        {'metric': 'accuracy', 'categories': 'default', 'dataset_name': 'math', 'subset_name': 'test', 'score': None}
    ] * 2
    report = ReportGenerator.gen_collection_report(pd.DataFrame(rows), 'data_collection', 'model')

    assert report.metrics[0].num == 0
    assert (report.primary_metric_identity, report.score) == (None, None)
    assert report.primary_metric_unavailable_reason.startswith('No sample was scored for the primary metric')
