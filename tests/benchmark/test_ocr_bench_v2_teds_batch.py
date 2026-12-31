"""TEDS.batch_evaluate must score the ground-truth HTML string in both serial and parallel mode."""
import pytest


def test_batch_evaluate_matches_between_serial_and_parallel() -> None:
    for module in ('apted', 'apted.helpers', 'distance', 'Levenshtein', 'lxml', 'lxml.etree', 'lxml.html', 'zss'):
        pytest.importorskip(module)
    from evalscope.benchmarks.ocr_bench.ocr_bench_v2.TEDS_metric import TEDS

    html = '<html><body><table><tr><td>a</td><td>b</td></tr></table></body></html>'
    pred_json = {'s1': html, 's2': html}
    true_json = {'s1': {'html': html}, 's2': {'html': html}}

    assert TEDS(n_jobs=1).batch_evaluate(pred_json, true_json) == {'s1': 1.0, 's2': 1.0}
    assert TEDS(n_jobs=2).batch_evaluate(pred_json, true_json) == {'s1': 1.0, 's2': 1.0}
