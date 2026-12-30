"""Regression tests for C# language normalization in the MultiPL-E adapters."""

from evalscope.api.dataset import Sample
from evalscope.api.registry import get_benchmark
from evalscope.benchmarks.multipl_e.utils import build_full_code, normalize_languages
from evalscope.config import TaskConfig


def test_cs_normalizes_to_csharp_for_extraction_and_runtime() -> None:
    assert normalize_languages('cs') == ('csharp', 'csharp')


def test_csharp_solution_receives_import_helpers() -> None:
    prediction = '```csharp\nclass Problem { public static long add(long x, long y) { return x + y; } }\n```'

    assembled = build_full_code(prediction, 'cs', [], '')

    assert 'using System;' in assembled
    assert 'class Problem { public static long add(long x, long y) { return x + y; } }' in assembled


def test_csharp_main_entrypoint_is_stripped() -> None:
    prediction = '```csharp\nclass Problem { public static void Main() {} }\n```'

    assembled = build_full_code(prediction, 'cs', [], '')

    assert 'public static void Main' not in assembled


def test_cs_prompt_is_fenced_with_csharp() -> None:
    config = TaskConfig(model='mock', datasets=['multiple_humaneval'])
    adapter = get_benchmark('multiple_humaneval', config)
    sample = Sample(input='class Problem {}', target='', metadata={'language': 'cs'})

    assert adapter.format_prompt_template(sample).startswith('```csharp\n')
