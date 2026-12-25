import plotly.graph_objects as go
import pytest
from plotly.offline import get_plotlyjs

from evalscope.api.metric.semantics import MetricIdentity
from evalscope.constants import PLOTLY_CDN_URL
from evalscope.metrics.semantics.baselines import SEMANTIC_BASELINES
from evalscope.perf.utils.report.perf_charts import ChartBuilder
from evalscope.report import Category, Metric, Report, ReportRef, Subset
from evalscope.report.data_frames import get_comparison_quality_report_df, get_quality_report_df
from evalscope.report.visualization import plot_multi_report_radar, plot_single_report_scores
from evalscope.service.app import create_app
from evalscope.service.blueprints.reports import (
    _apply_chart_theme,
    _build_report_meta,
    _match_radar_slots,
    _report_to_service_dict,
)


def test_apply_chart_theme_uses_light_template_for_light_console() -> None:
    fig = go.Figure()

    _apply_chart_theme(fig, 'light')

    assert fig.layout.template.layout.plot_bgcolor == 'white'
    assert fig.layout.template.layout.paper_bgcolor == 'white'


def test_console_radar_moves_legend_below_plot_without_changing_score_scale() -> None:
    fig = go.Figure(go.Scatterpolar(r=[0.2, 0.8], theta=['a', 'b']))
    fig.update_layout(polar_radialaxis_range=[0, 1])

    _apply_chart_theme(fig, 'light')

    assert fig.layout.legend.orientation == 'h'
    assert fig.layout.legend.y < 0
    assert fig.layout.polar.radialaxis.range == (0, 1)
    assert tuple(fig.data[0].r) == (0.2, 0.8)


def test_radar_preserves_model_slots_for_reordered_runs_and_missing_scores() -> None:
    refs = [ReportRef(run_id=name, model_id='model') for name in ('last', 'missing', 'first')]
    fig = go.Figure([go.Scatterpolar(name='model (first)'), go.Scatterpolar(name='model (last)')])

    _match_radar_slots(fig, refs, 'light')

    assert [trace.legendrank for trace in fig.data] == [2, 0]
    assert fig.data[0].line.color != fig.data[1].line.color
    assert all(trace.line.color == trace.marker.color for trace in fig.data)


def test_apply_chart_theme_keeps_dark_template_as_safe_default() -> None:
    fig = go.Figure()

    _apply_chart_theme(fig, 'invalid')

    assert fig.layout.template.layout.plot_bgcolor == 'rgb(17,17,17)'
    assert fig.layout.template.layout.paper_bgcolor == 'rgb(17,17,17)'


@pytest.mark.parametrize(
    'template',
    [
        {'layout': {'paper_bgcolor': '#f8f9fa', 'legend': {'bordercolor': '#123456'}}},
        go.layout.Template(layout={'paper_bgcolor': '#f8f9fa', 'legend': {'bordercolor': '#123456'}}),
    ],
    ids=['dict', 'template-object'],
)
def test_perf_chart_layout_reads_colors_from_structured_templates(template: object) -> None:
    layout = ChartBuilder.layout(template=template)

    assert layout['template'] is template
    assert layout['hoverlabel'] == {'bgcolor': '#f8f9fa', 'bordercolor': '#123456'}


def _hydrated(report: Report) -> Report:
    """Round-trip a report through the read path so its metric semantics are resolved.

    ``Report(...)`` leaves ``Metric.semantics`` unset, and the primary metric is chosen from the
    resolved role rather than from metric order. Production only ever reads a report through
    ``from_dict``, so a test that constructs one directly would assert against a state that
    cannot occur.
    """
    return Report.from_dict(report.to_dict())


def test_build_report_meta_exposes_primary_metric_identity(monkeypatch) -> None:
    identity = MetricIdentity(name='output_throughput', aggregation='mean')
    semantics = SEMANTIC_BASELINES['perf.throughput.tokens_per_second']
    report = Report(
        dataset_name='throughput_suite',
        dataset_pretty_name='Throughput Suite',
        model_name='test-model',
        metrics=[
            Metric(
                identity=identity,
                semantics=semantics,
                categories=[Category(name=('default', ), subsets=[Subset(name='main', score=512.0, num=1)])],
            )
        ],
        primary_metric_identity=identity,
    )
    monkeypatch.setattr(
        'evalscope.service.blueprints.reports.get_report_list',
        lambda _paths: [report],
    )

    metadata = _build_report_meta(ReportRef(run_id='run', model_id='test-model'), '/tmp')

    assert metadata['run_id'] == 'run'
    assert metadata['model_id'] == 'test-model'
    assert metadata['primary_metrics'] == [{
        'dataset_name': 'throughput_suite',
        'dataset_pretty_name': 'Throughput Suite',
        'identity': identity.model_dump(),
        'score': 512.0,
        'semantics': semantics.model_dump(mode='json'),
    }]
    assert metadata['dataset_name'] == 'throughput_suite'
    assert metadata['dataset_pretty_name'] == 'Throughput Suite'
    assert set(('quality_ratio', '_quality_group')).isdisjoint(metadata)
    assert set(('metric_name', 'score', 'dataset_scores')).isdisjoint(metadata)


def test_build_report_meta_picks_the_primary_identity_not_the_first_metric(monkeypatch) -> None:
    """The declared structured identity, not metric order, selects the conclusion."""
    accuracy_identity = MetricIdentity(name='accuracy', aggregation='mean')
    normalized_identity = MetricIdentity(name='normalized_score', aggregation='mean')
    accuracy_semantics = SEMANTIC_BASELINES['quality.accuracy.ratio']
    normalized_semantics = SEMANTIC_BASELINES['quality.score.ratio']
    report = Report(
        dataset_name='document_suite',
        model_name='test-model',
        metrics=[
            Metric(
                identity=accuracy_identity,
                semantics=accuracy_semantics,
                categories=[Category(name=('default', ), subsets=[Subset(name='main', score=0.1, num=2)])],
            ),
            Metric(
                identity=normalized_identity,
                semantics=normalized_semantics,
                categories=[Category(name=('default', ), subsets=[Subset(name='main', score=0.9, num=2)])],
            ),
        ],
        primary_metric_identity=normalized_identity,
    )
    monkeypatch.setattr(
        'evalscope.service.blueprints.reports.get_report_list',
        lambda _paths: [report],
    )

    metadata = _build_report_meta(ReportRef(run_id='run', model_id='test-model'), '/tmp')

    assert report.primary_metric.score == 0.9
    assert metadata['primary_metrics'][0]['identity'] == normalized_identity.model_dump()
    assert metadata['primary_metrics'][0]['score'] == 0.9
    assert set(('quality_ratio', '_quality_group')).isdisjoint(metadata)
    payload = _report_to_service_dict(report)
    assert payload['primary_metric_identity'] == normalized_identity.model_dump()
    assert set(('score', 'metric_name', 'dataset_scores')).isdisjoint(payload)


def test_build_report_meta_does_not_rank_multiple_datasets(monkeypatch) -> None:
    reports = [
        _semantic_report('accuracy', 0.8, 'quality.accuracy.ratio'),
        _semantic_report('f1', 0.6, 'quality.f1.ratio'),
    ]
    monkeypatch.setattr(
        'evalscope.service.blueprints.reports.get_report_list',
        lambda _paths: reports,
    )

    metadata = _build_report_meta(ReportRef(run_id='run', model_id='test-model'), '/tmp')

    assert len(metadata['primary_metrics']) == 2
    assert set(('quality_ratio', '_quality_group')).isdisjoint(metadata)


def _semantic_report(dataset_name: str, score: float, semantic_id: str) -> Report:
    semantics = SEMANTIC_BASELINES[semantic_id]
    identity = MetricIdentity(name=dataset_name, aggregation='mean')
    return Report(
        dataset_name=dataset_name,
        model_name='test-model',
        metrics=[
            Metric(
                identity=identity,
                semantics=semantics,
                categories=[Category(name=('default', ), subsets=[Subset(name='main', score=score, num=1)])],
            )
        ],
        primary_metric_identity=identity,
    )


def test_comparison_chart_uses_quality_ratio_and_keeps_native_labels() -> None:
    quality_df = get_quality_report_df([
        _semantic_report('points', 87.5, 'quality.score.points_100'),
        _semantic_report('error', 0.2, 'quality.error_rate.ratio'),
    ])

    assert quality_df['Score'].tolist() == pytest.approx([0.875, 0.8])
    assert quality_df['Display Score'].tolist() == ['87.5%', '20%']

    figure = plot_single_report_scores(quality_df)
    assert figure.layout.yaxis.range == (0, 1)
    assert list(figure.data[0].text) == ['87.5%', '20%']


def test_comparison_chart_omits_unbounded_metrics() -> None:
    quality_df = get_quality_report_df([
        _semantic_report('throughput', 512.0, 'perf.throughput.tokens_per_second'),
    ])

    assert quality_df.empty
    assert plot_single_report_scores(quality_df) is None


def test_comparison_chart_keeps_separate_runs_of_the_same_model() -> None:
    first_ref = ReportRef(run_id='20260810_100000', model_id='test-model')
    second_ref = ReportRef(run_id='20260810_110000', model_id='test-model')
    quality_df = get_comparison_quality_report_df([
        (first_ref, [_semantic_report('points', 75.0, 'quality.score.points_100')]),
        (second_ref, [_semantic_report('points', 90.0, 'quality.score.points_100')]),
    ])

    assert quality_df['Model'].tolist() == [
        'test-model (20260810_100000)',
        'test-model (20260810_110000)',
    ]
    figure = plot_multi_report_radar(quality_df)
    assert [trace.name for trace in figure.data] == [
        'test-model (20260810_100000)',
        'test-model (20260810_110000)',
    ]


@pytest.mark.parametrize('theme', ['light', 'dark'])
def test_offline_radar_exports_the_online_figure(monkeypatch: pytest.MonkeyPatch, theme: str) -> None:
    reports = [
        _semantic_report('points', 87.5, 'quality.score.points_100'),
        _semantic_report('error', 0.2, 'quality.error_rate.ratio'),
        _semantic_report('accuracy', 0, 'quality.accuracy.ratio'),
        _semantic_report('throughput', 512, 'perf.throughput.tokens_per_second'),
    ]
    extra = _semantic_report('extra', 0.5, 'quality.accuracy.ratio')
    monkeypatch.setattr(
        'evalscope.service.blueprints.reports.load_multi_report_groups',
        lambda root, refs: [(refs[0], [*reports, extra]), (refs[1], reports)],
    )
    figures = []
    to_html = go.Figure.to_html

    def capture(fig: go.Figure, **kwargs: object) -> str:
        figures.append(fig)
        return to_html(fig, **kwargs)

    monkeypatch.setattr(go.Figure, 'to_html', capture)
    client = create_app().test_client()
    url = '/api/v1/reports/charts/radar'
    params = {'report': ['second/model', 'first/model'], 'theme': theme, 'lang': 'zh', 'root_path': 'private-root'}
    online = client.get(url, query_string=params)
    offline = client.get(url, query_string={**params, 'offline': '1'})

    assert online.status_code == offline.status_code == 200
    assert PLOTLY_CDN_URL in online.text and 'Content-Disposition' not in online.headers
    assert offline.headers['Content-Disposition'].startswith('attachment')
    assert offline.mimetype == 'text/html'
    assert f'lang="zh" data-theme="{theme}"' in offline.text
    assert 'second/model · first/model' in offline.text and 'private-root' not in offline.text
    assert PLOTLY_CDN_URL not in offline.text and '<script src=' not in offline.text
    assert 'Plotly.js MIT License' in offline.text
    bundle = get_plotlyjs()
    assert bundle not in online.text and offline.text.count(bundle) == 1

    online_fig, exported = figures
    assert online_fig.to_json() == exported.to_json()
    assert [trace.name for trace in exported.data] == ['model (first)', 'model (second)']
    assert [trace.legendrank for trace in exported.data] == [1, 0]
    assert exported.data[1].line.color == ('#6c57e8' if theme == 'light' else '#818cf8')
    for trace in exported.data:
        assert list(trace.theta) == ['points', 'error', 'accuracy']
        assert list(trace.r) == pytest.approx([0.875, 0.8, 0])
        assert list(trace.customdata[1]) == ['error:mean', '20%']


@pytest.mark.parametrize('other', ['disjoint', 'unbounded', 'missing'])
def test_offline_radar_requires_comparable_scores_in_every_report(monkeypatch: pytest.MonkeyPatch, other: str) -> None:
    first = [_semantic_report('accuracy', 0.6, 'quality.accuracy.ratio')]
    second = {
        'disjoint': [_semantic_report('error', 0.1, 'quality.error_rate.ratio')],
        'unbounded': [_semantic_report('speed', 512, 'perf.throughput.tokens_per_second')],
        'missing': [],
    }[other]
    monkeypatch.setattr(
        'evalscope.service.blueprints.reports.load_multi_report_groups',
        lambda root, refs: [(refs[0], first), (refs[1], second)],
    )
    response = create_app().test_client().get(
        '/api/v1/reports/charts/radar', query_string={'report': ['a/one', 'b/two'], 'offline': '1'}
    )
    assert response.status_code == 422
    assert 'No comparable datasets' in response.json['error']
    assert 'Content-Disposition' not in response.headers


def test_offline_radar_escapes_report_and_plotly_labels(monkeypatch: pytest.MonkeyPatch) -> None:
    report = _semantic_report('accuracy', 0.7, 'quality.accuracy.ratio')
    report.dataset_name = '</script><b>dataset</b>'
    monkeypatch.setattr(
        'evalscope.service.blueprints.reports.load_multi_report_groups',
        lambda root, refs: [(ref, [report]) for ref in refs],
    )
    response = create_app().test_client().get(
        '/api/v1/reports/charts/radar', query_string={'report': ['run/A&B<br>', 'run/plain'], 'offline': '1'}
    )
    assert response.status_code == 200
    assert 'run/A&amp;B&lt;br&gt;' in response.text
    assert '</script><b>dataset' not in response.text
    plot = response.text.rsplit('Plotly.newPlot(', 1)[-1]
    assert 'A&amp;B&lt;br&gt;' in plot and '&lt;b&gt;dataset&lt;' in plot


def test_offline_radar_requires_multiple_reports() -> None:
    response = create_app().test_client().get(
        '/api/v1/reports/charts/radar', query_string={'report': 'a/model', 'offline': '1'}
    )
    assert response.status_code == 400
    assert 'Content-Disposition' not in response.headers
