"""OCRBench-v2 chart parsing must compare the prediction with the reference chart, not itself."""
import pytest


def _utils(monkeypatch: pytest.MonkeyPatch):
    for module in ('apted', 'apted.helpers', 'distance', 'Levenshtein', 'lxml', 'lxml.etree', 'lxml.html', 'zss'):
        pytest.importorskip(module)
    from evalscope.benchmarks.ocr_bench.ocr_bench_v2 import utils

    class ExactHtmlTeds:
        def evaluate(self, pred_html: str, gt_html: str) -> float:
            return 1.0 if pred_html == gt_html else 0.0

    monkeypatch.setattr(utils, 'teds', ExactHtmlTeds())
    return utils


def test_chart_parsing_scores_against_the_reference_chart(monkeypatch: pytest.MonkeyPatch) -> None:
    utils = _utils(monkeypatch)
    reference = {'revenue': ['100'], 'cost': ['50']}
    doc = {
        'question': 'Parse the chart.',
        'answers': [str(reference)],
        'type': 'chart parsing en',
        'eval': 'None',
    }

    assert utils.ocrbench_v2_process_results(doc, str(reference)) == 1.0
    assert utils.ocrbench_v2_process_results(doc, str({'revenue': ['999'], 'cost': ['1']})) == 0.0


def test_chart_parsing_version_tracks_the_scoring_fix(monkeypatch: pytest.MonkeyPatch) -> None:
    for module in ('apted', 'apted.helpers', 'distance', 'Levenshtein', 'lxml', 'lxml.etree', 'lxml.html', 'zss'):
        pytest.importorskip(module)
    from evalscope.api.registry import get_benchmark
    from evalscope.benchmarks.ocr_bench.ocr_bench_v2 import ocr_bench_v2_adapter
    from evalscope.config import TaskConfig

    monkeypatch.setattr(ocr_bench_v2_adapter, 'check_import', lambda *a, **k: True)
    adapter = get_benchmark('ocr_bench_v2', TaskConfig(model='mock', datasets=['ocr_bench_v2']))
    assert adapter.benchmark_meta.evaluation_version == 'v1.3'
