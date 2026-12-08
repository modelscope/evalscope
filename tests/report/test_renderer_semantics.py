"""Semantic display coverage for the standalone HTML report."""

import re
from pathlib import Path

import pytest

from evalscope.report import renderer
from evalscope.report.report import Report


@pytest.fixture
def report() -> Report:
    return Report.from_dict({
        'dataset_name': 'gsm8k',
        'dataset_pretty_name': 'GSM8K',
        'model_name': 'fixture-model',
        'metrics': [{
            'name': 'mean_acc',
            'categories': [{
                'name': ['default'],
                'subsets': [{
                    'name': 'test',
                    'score': 0.8567,
                    'num': 10,
                }],
            }],
        }],
    })


def test_html_uses_semantic_labels_values_and_raw_name_tooltips(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, report: Report
) -> None:
    monkeypatch.setattr(renderer, 'get_report_list', lambda _: [report])
    monkeypatch.setattr(renderer, '_overview_chart_div', lambda _: '')
    monkeypatch.setattr(renderer, '_sunburst_chart_div', lambda _: '')
    monkeypatch.setattr(renderer, '_subset_chart_div', lambda _: '')

    output = renderer.gen_html_report_file(str(tmp_path))
    html = Path(output).read_text(encoding='utf-8')

    assert 'title="accuracy:mean">Accuracy ↑</span>' in html
    assert '<span class="score-pill" data-score="0.8567">85.7%</span>' in html
    assert '<td class="score-cell">85.7%</td>' in html


def test_subset_charts_use_distinct_ids_for_similar_model_names(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, report: Report
) -> None:
    for model_name in ('model.v1', 'model_v1'):
        report.model_copy(update={'model_name': model_name}).to_json(str(tmp_path / model_name / 'gsm8k.json'))
    monkeypatch.setattr(renderer, '_overview_chart_div', lambda _: '')
    monkeypatch.setattr(renderer, '_sunburst_chart_div', lambda _: '')

    output = renderer.gen_html_report_file(str(tmp_path))
    html = Path(output).read_text(encoding='utf-8')
    chart_ids = re.findall(r'<div id="([^"]+)" class="plotly-graph-div"', html)

    assert len(chart_ids) == 2
    assert len(set(chart_ids)) == 2
