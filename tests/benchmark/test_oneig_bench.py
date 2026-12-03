# Copyright (c) Alibaba, Inc. and its affiliates.
"""Data loading and corpus score regressions for OneIG-Bench."""

import json
from collections import Counter
from pathlib import Path

import pytest

from evalscope.api.registry import get_benchmark
from evalscope.benchmarks.text2image.oneig_scoring import text_counts, text_score
from evalscope.config import TaskConfig


def test_oneig_loads_test_subset_through_standard_loader(tmp_path: Path) -> None:
    records = [
        {'prompt': '绘制一个中文标题', 'reference_text': "['标题']", 'language': 'zh'},
        {'prompt': '绘制一句话', 'reference_text': "['你好']", 'language': 'zh'},
    ]
    (tmp_path / 'zh_text_test.jsonl').write_text(
        '\n'.join(json.dumps(row, ensure_ascii=False) for row in records), encoding='utf-8'
    )
    config = TaskConfig(
        datasets=['oneig_bench'],
        dataset_args={'oneig_bench': {'local_path': str(tmp_path), 'subset_list': ['zh_text']}},
        limit=1,
    )
    data, _ = get_benchmark('oneig_bench', config).load_from_disk()
    sample, = data['zh_text']
    assert sample.input[0].content == records[0]['prompt']
    assert sample.metadata['reference_text'] == records[0]['reference_text']


def test_oneig_text_pools_edit_distance_completion_and_word_counts() -> None:
    counts = Counter(text_counts("['Alpha', 'Beta']", 'Alpha Beta'))
    counts.update(text_counts("['Alpha', 'Beta', 'Wine']", ''))
    # Average ED 7.5, one exact match in two images, and two words matched out of five.
    assert text_score(counts, 2, 'en') == pytest.approx(0.9775)


def test_oneig_chinese_text_ignores_space_and_uses_character_counts() -> None:
    counts = text_counts("['红色', '立方体']", '红 色，立 方 体')
    assert counts == {'edit_distance': 0, 'exact_matches': 1, 'matched_units': 5, 'reference_units': 5}
    assert text_score(counts, 1, 'zh') == 1.0
