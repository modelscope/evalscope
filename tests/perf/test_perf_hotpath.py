"""Regression tests for the perf ingestion, accumulator, and response_details hot paths."""
import asyncio
import os
from collections import OrderedDict
from typing import Any

import pytest

from evalscope.perf.arguments import Arguments
from evalscope.perf.core.metrics_consumer import statistic_benchmark_metric
from evalscope.perf.utils.benchmark_util import BenchmarkData, MetricsAccumulator
from evalscope.perf.utils.perf_models import response_details


class _DummyPlugin:
    def parse_responses(self, responses, request=None, **kwargs):
        return 128, 128


def _make_args(tmp_path, number: int = 5, **kwargs: Any) -> Arguments:
    kwargs.setdefault('log_every_n_query', 10000)
    args = Arguments(model='test-model', api='openai', **kwargs)
    args.number = number
    args.outputs_dir = str(tmp_path)
    return args


def test_finalize_inter_chunk_latency_and_pd_median_immutability():
    plugin = _DummyPlugin()

    # 0 and 1 chunk times -> empty inter_chunk_latency, no PD metrics
    for times in ([], [10.0]):
        d = BenchmarkData(
            request='{}',
            start_time=0.0,
            completed_time=1.0,
            query_latency=1.0,
            chunk_times=list(times),
            success=True,
            prompt_tokens=10,
            completion_tokens=20,
            is_stream=True,
        )
        d.finalize(plugin, enable_pd_metrics=True)
        assert d.inter_chunk_latency == []
        assert d.pd_handoff_latency is None
        assert d.pd_handoff_overhead is None

    # Odd steady count: first chunk latency = 0.50, steady = [0.10, 0.30, 0.20] -> median 0.20 -> overhead 0.30
    odd_chunk_times = [1.0, 1.5, 1.6, 1.9, 2.1]
    d_odd = BenchmarkData(
        request='{}',
        start_time=0.0,
        completed_time=2.1,
        query_latency=2.1,
        chunk_times=list(odd_chunk_times),
        success=True,
        prompt_tokens=10,
        completion_tokens=20,
        is_stream=True,
    )
    d_odd.finalize(plugin, enable_pd_metrics=True)
    expected_odd = [0.5, 0.1, 0.3, 0.2]
    assert d_odd.inter_chunk_latency == pytest.approx(expected_odd)
    assert d_odd.pd_handoff_latency == pytest.approx(0.5)
    assert d_odd.pd_handoff_overhead == pytest.approx(0.3)
    # Sorting steady latencies must not mutate inter_chunk_latency
    assert d_odd.inter_chunk_latency == pytest.approx(expected_odd)

    # Even steady count: steady = [0.40, 0.10, 0.30, 0.20] -> median 0.25; handoff 0.10 -> clamped to 0.0
    even_chunk_times = [1.0, 1.1, 1.5, 1.6, 1.9, 2.1]
    d_even = BenchmarkData(
        request='{}',
        start_time=0.0,
        completed_time=2.1,
        query_latency=2.1,
        chunk_times=list(even_chunk_times),
        success=True,
        prompt_tokens=10,
        completion_tokens=20,
        is_stream=True,
    )
    d_even.finalize(plugin, enable_pd_metrics=True)
    assert d_even.inter_chunk_latency == pytest.approx([0.1, 0.4, 0.1, 0.3, 0.2])
    assert d_even.pd_handoff_latency == pytest.approx(0.1)
    assert d_even.pd_handoff_overhead == 0.0


@pytest.mark.parametrize(
    'messages,expected',
    [
        (None, {}),
        ([], {}),
        ('not_a_dict', {}),
        ([None, 123, 'text', []], {}),
        ({'choices': [{'index': 0, 'delta': {'content': 'x'}, 'finish_reason': None}]}, {}),
        ({'choices': [{'finish_reason': 'stop'}]}, {'finish_reason': 'stop'}),
        (
            {'choices': [{'finish_reason': 'stop'}, {'finish_reason': 'length'}]},
            {'finish_reason': 'length'},
        ),
        (
            {'choices': [{'finish_reason': 'length'}, {'finish_reason': 'stop'}]},
            {'finish_reason': 'length'},
        ),
        (
            {'choices': [{'finish_reason': 'end_turn'}, {'finish_reason': 'tool_use'}]},
            {'finish_reason': 'end_turn'},
        ),
        ({'stop_reason': 'end_turn'}, {'finish_reason': 'end_turn'}),
        ({'incomplete_details': {'reason': 'max_output_tokens'}}, {'finish_reason': 'length'}),
        ({'incomplete_details': None, 'stop_reason': 'stop'}, {'finish_reason': 'stop'}),
        ({'type': 'message_delta', 'delta': {'stop_reason': 'max_tokens'}}, {'finish_reason': 'length'}),
        ({'type': 'message_delta', 'delta': {'stop_reason': 'end_turn'}}, {'finish_reason': 'end_turn'}),
        ({'response': None, 'choices': [{'finish_reason': 'stop'}]}, {'finish_reason': 'stop'}),
        ({'response': {}, 'choices': [{'finish_reason': 'stop'}]}, {'finish_reason': 'stop'}),
        (
            {'response': {'usage': {'completion_tokens_details': {'reasoning_tokens': 42, 'text_tokens': 100}}}},
            {'reasoning_tokens': 42, 'text_tokens': 100},
        ),
        (
            {'response': {'usage': {'output_tokens_details': {'reasoning_tokens': -1, 'text_tokens': True}}}},
            {},
        ),
        (
            {'response': {'usage': {'completion_tokens_details': {'reasoning_tokens': 1 << 63}}}},
            {},
        ),
        (
            [
                {'choices': [{'index': 0, 'delta': {'content': 'a'}, 'finish_reason': None}]},
                {'choices': [{'index': 0, 'delta': {}, 'finish_reason': 'stop'}]},
                {'usage': {'completion_tokens_details': {'reasoning_tokens': 12, 'text_tokens': 30}}},
                {'choices': [{'index': 0, 'delta': {}, 'finish_reason': 'length'}]},
            ],
            {'finish_reason': 'length', 'reasoning_tokens': 12, 'text_tokens': 30},
        ),
        (OrderedDict([('choices', [OrderedDict([('finish_reason', 'content_filter')])])]), {'finish_reason': 'content_filter'}),
        ({'response': OrderedDict([('stop_reason', 'tool_use')])}, {'finish_reason': 'tool_use'}),
    ],
)
def test_response_details_equivalence(messages, expected):
    assert response_details(messages) == expected


def test_metrics_consumer_drains_buffered_queue_and_closes_sqlite_cleanly(tmp_path):
    """Buffered items drain via get_nowait and SQLite closes with no leftover WAL/SHM files."""

    async def go():
        args = _make_args(tmp_path, number=25, enable_pd_metrics=True)
        q: asyncio.Queue = asyncio.Queue()
        completed = asyncio.Event()

        chunk = {
            'id': 'c1',
            'object': 'chat.completion.chunk',
            'created': 1,
            'model': 'm',
            'choices': [{'index': 0, 'delta': {'content': 'x'}, 'finish_reason': None}],
        }
        chunk_last = {
            'id': 'c1',
            'object': 'chat.completion.chunk',
            'created': 1,
            'model': 'm',
            'choices': [{'index': 0, 'delta': {}, 'finish_reason': 'stop'}],
            'usage': {'completion_tokens_details': {'reasoning_tokens': 5, 'text_tokens': 20}},
        }
        for i in range(25):
            t0 = 1000.0 + i * 0.01
            d = BenchmarkData(
                request=f'{{"id": {i}}}',
                start_time=t0,
                completed_time=t0 + 0.5,
                chunk_times=[t0 + 0.05 + j * 0.01 for j in range(10)],
                response_messages=[dict(chunk) for _ in range(9)] + [dict(chunk_last)],
                success=True,
                prompt_tokens=32,
                is_stream=True,
            )
            q.put_nowait(d)
        completed.set()

        metrics, _, _, db_path = await statistic_benchmark_metric(q, args, _DummyPlugin(), completed)
        assert metrics.total_requests == 25
        assert metrics.succeed_requests == 25
        assert os.path.exists(db_path)
        assert not os.path.exists(db_path + '-wal')
        assert not os.path.exists(db_path + '-shm')

    asyncio.run(go())


def test_metrics_consumer_rolls_back_and_closes_on_error(tmp_path, monkeypatch):
    """An unexpected exception during consumption rolls back the transaction and closes SQLite."""
    import evalscope.perf.core.metrics_consumer as mc

    calls = {'n': 0}

    def flaky_insert(*args, **kwargs):
        calls['n'] += 1
        if calls['n'] >= 3:
            raise RuntimeError('simulated db failure')

    monkeypatch.setattr(mc, 'insert_benchmark_data', flaky_insert)

    async def go():
        args = _make_args(tmp_path, number=5)
        q: asyncio.Queue = asyncio.Queue()
        completed = asyncio.Event()
        for i in range(5):
            d = BenchmarkData(
                request='{}',
                start_time=float(i),
                completed_time=float(i) + 1.0,
                query_latency=1.0,
                first_chunk_latency=0.2,
                prompt_tokens=10,
                completion_tokens=5,
                is_stream=True,
                success=True,
            )
            d.request = '{}'
            d.response_messages = []
            q.put_nowait(d)
        completed.set()

        with pytest.raises(RuntimeError, match='simulated db failure'):
            await statistic_benchmark_metric(q, args, _DummyPlugin(), completed)

    asyncio.run(go())
