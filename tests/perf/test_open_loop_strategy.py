import asyncio
from types import SimpleNamespace
from typing import AsyncIterator, Dict, List, Optional, Tuple

import pytest

from evalscope.perf.arguments import Arguments
from evalscope.perf.core.strategies import open_loop
from evalscope.perf.core.strategies.open_loop import OpenLoopStrategy
from evalscope.perf.utils.body_meta import BODY_META_ARRIVAL_OFFSET, BODY_META_IS_WARMUP


class FakeClient:

    def __init__(self) -> None:
        self.request_ids: List[int] = []

    async def post(self, request: Dict[str, int]) -> SimpleNamespace:
        self.request_ids.append(request['id'])
        return SimpleNamespace(is_warmup=False)


@pytest.mark.parametrize('use_trace_offsets', [True, False], ids=['trace', 'poisson'])
@pytest.mark.parametrize(
    ('duration', 'wake_offset', 'expected_ids'),
    [
        pytest.param(0.5, 0.0, [1], id='on-time'),
        pytest.param(0.5, -0.0005, [1], id='early-wake-after-deadline'),
        pytest.param(1.0, -0.0005, [1], id='early-wake-at-deadline'),
        pytest.param(1.5, -0.0005, [1, 2], id='early-wake-in-window'),
        pytest.param(1.5, 0.6, [1], id='late-wake'),
    ],
)
def test_schedule_stops_dispatching_at_duration_deadline(
    monkeypatch: pytest.MonkeyPatch,
    use_trace_offsets: bool,
    duration: float,
    wake_offset: float,
    expected_ids: List[int],
) -> None:
    current_time = 0.0

    def perf_counter() -> float:
        return current_time

    async def sleep(seconds: float) -> None:
        nonlocal current_time
        current_time += max(0, seconds + wake_offset)

    async def request_generator(requests: List[dict]) -> AsyncIterator[Tuple[dict, bool]]:
        for request in requests:
            yield request, False

    async def run() -> List[int]:
        requests = [{'id': 1}, {'id': 2}]
        if use_trace_offsets:
            requests[0][BODY_META_ARRIVAL_OFFSET] = 0.0
            requests[1][BODY_META_ARRIVAL_OFFSET] = 1.0
        else:
            monkeypatch.setattr(
                open_loop.np.random, 'exponential', lambda *args, **kwargs: open_loop.np.array([0.0, 1.0])
            )
        # Poisson offsets are rescaled to n / rate. Both schedules target 0 s and 1 s.
        args = Arguments(model='m', api='openai', open_loop=True, rate=2.0, number=2, duration=duration)
        args.rate = 2.0
        args.number = 2
        client = FakeClient()
        strategy = OpenLoopStrategy(args, None, client, asyncio.Queue(), request_generator(requests))
        await strategy.run()
        return client.request_ids

    monkeypatch.setattr(open_loop.time, 'perf_counter', perf_counter)
    monkeypatch.setattr(open_loop.asyncio, 'sleep', sleep)

    assert asyncio.run(run()) == expected_ids


@pytest.mark.parametrize('warmup_count', [0, 2])
@pytest.mark.parametrize(
    ('duration', 'expected_benchmark_ids'),
    [(0.5, [2, 3]), (1.0, [2, 3, 4]), (None, [2, 3, 4, 5])],
)
def test_trace_duration_starts_at_first_measured_dispatch(
    monkeypatch: pytest.MonkeyPatch,
    warmup_count: int,
    duration: Optional[float],
    expected_benchmark_ids: List[int],
) -> None:
    current_time = 0.0

    def perf_counter() -> float:
        return current_time

    async def sleep(seconds: float) -> None:
        nonlocal current_time
        current_time += seconds

    async def request_generator() -> AsyncIterator[Tuple[dict, bool]]:
        for i in range(warmup_count):
            yield {'id': i, BODY_META_ARRIVAL_OFFSET: float(i), BODY_META_IS_WARMUP: True}, False
        # The idle gap before measured traffic must not consume its duration.
        for i, offset in enumerate([10.0, 10.25, 10.5, 11.0], start=2):
            yield {'id': i, BODY_META_ARRIVAL_OFFSET: offset}, False

    async def run() -> None:
        args = Arguments(model='m', api='openai', open_loop=True, rate=1.0, duration=duration)
        args.rate = 1.0
        client = FakeClient()
        queue = asyncio.Queue()
        strategy = OpenLoopStrategy(args, None, client, queue, request_generator())
        await strategy.run()
        assert sorted(client.request_ids) == list(range(warmup_count)) + expected_benchmark_ids
        results = [queue.get_nowait() for _ in range(queue.qsize())]
        assert sum(result.is_warmup for result in results) == warmup_count
        assert current_time == (11.0 if duration is None else 10.0 + duration)

    monkeypatch.setattr(open_loop.time, 'perf_counter', perf_counter)
    monkeypatch.setattr(open_loop.asyncio, 'sleep', sleep)
    asyncio.run(run())


@pytest.mark.parametrize('last_offset', [5.25, 6.0])
def test_trace_drain_log_uses_measured_deadline(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    last_offset: float,
) -> None:
    current_time = 0.0

    def perf_counter() -> float:
        return current_time

    async def sleep(seconds: float) -> None:
        nonlocal current_time
        current_time += seconds

    async def request_generator() -> AsyncIterator[Tuple[dict, bool]]:
        yield {'id': 0, BODY_META_ARRIVAL_OFFSET: 0.0, BODY_META_IS_WARMUP: True}, False
        yield {'id': 1, BODY_META_ARRIVAL_OFFSET: 5.0}, False
        yield {'id': 2, BODY_META_ARRIVAL_OFFSET: last_offset}, False

    async def run() -> None:
        args = Arguments(model='m', api='openai', open_loop=True, rate=1.0, duration=0.5)
        args.rate = 1.0
        client = FakeClient()
        strategy = OpenLoopStrategy(args, None, client, asyncio.Queue(), request_generator())
        await strategy.run()
        assert sorted(client.request_ids) == ([0, 1, 2] if last_offset < 5.5 else [0, 1])

    monkeypatch.setattr(open_loop.time, 'perf_counter', perf_counter)
    monkeypatch.setattr(open_loop.asyncio, 'sleep', sleep)
    with caplog.at_level('INFO', logger='evalscope'):
        asyncio.run(run())
    drain_logs = [record.message for record in caplog.records if 'in-flight request(s)' in record.message]
    assert bool(drain_logs) == (last_offset >= 5.5)
