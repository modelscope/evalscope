import json
from evalscope.api.registry import get_benchmark
from tests.benchmark.test_x2i_text_rendering import TestOneIGCorpusAggregation


def test_probe(monkeypatch):
    adapter = get_benchmark('oneig_bench')
    sample_scores = [
        TestOneIGCorpusAggregation._sample_score(0, {'ed': {'numerator': 10, 'denominator': 2}, 'cr': {'numerator': 1, 'denominator': 2}, 'wac': {'numerator': 4, 'denominator': 6}}),
        TestOneIGCorpusAggregation._sample_score(1, {'ed': {'numerator': 30, 'denominator': 2}, 'cr': {'numerator': 1, 'denominator': 2}, 'wac': {'numerator': 2, 'denominator': 6}}),
    ]
    aggs = adapter.aggregate_scores(sample_scores)
    for a in aggs:
        print('AGG:', a.metric_name, a.dimensions, a.score, '| meta:', a.metadata)
