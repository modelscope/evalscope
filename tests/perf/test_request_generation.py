import argparse
import asyncio
import threading
from contextlib import aclosing
from itertools import islice
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple
from unittest.mock import Mock, patch

import numpy as np
import pytest
from pytest import MonkeyPatch

from evalscope.perf.arguments import Arguments, add_argument
from evalscope.perf.benchmark import get_requests
from evalscope.perf.plugin.datasets.base import DatasetPluginBase
from evalscope.perf.plugin.datasets.random_dataset import RandomDatasetPlugin, _get_random_generation_context
from evalscope.perf.plugin.registry import ApiRegistry, DatasetRegistry
from evalscope.perf.utils.body_meta import BODY_META_HEADERS
from evalscope.perf.utils.worker_util import resolve_dataset_generation_workers

# ---------------------------------------------------------------------------
# Test helpers
# ---------------------------------------------------------------------------

def _make_random_plugin(args: Arguments) -> RandomDatasetPlugin:
    """Create a lightweight RandomDatasetPlugin without running ``__init__``."""
    plugin = object.__new__(RandomDatasetPlugin)
    plugin.query_parameters = args
    plugin.number = args.total_count
    plugin.tokenizer = None
    plugin.allowed_tokens = np.arange(100)
    plugin.prefix_pool = [[]]
    plugin.prefix_length = 0
    return plugin


class _ParallelDatasetPlugin(DatasetPluginBase):
    last_workers: int = 0

    def build_messages(self) -> Iterator[str]:
        raise AssertionError('serial generation should not be used')

    def supports_parallel_message_generation(self, total_count: Optional[int] = None) -> bool:
        return True

    def build_messages_parallel(self, total_count: int, workers: int) -> List[str]:
        type(self).last_workers = workers
        return [f'message-{index}' for index in range(total_count)]


class _FakeApiPlugin:

    def build_request(self, messages: str) -> Dict[str, str]:
        return {'payload': messages}


class _NoneApiPlugin:
    """Simulates a plugin that returns None for every message (unusable input)."""

    def build_request(self, messages: str) -> Optional[Dict[str, str]]:
        return None


class _SerialDatasetPlugin(DatasetPluginBase):

    def build_messages(self) -> Iterator[str]:
        for index in range(3):
            yield f'message-{index}'

    def supports_parallel_message_generation(self, total_count: Optional[int] = None) -> bool:
        return False


async def _collect_requests(args: Arguments) -> List:
    return [item async for item in get_requests(args, _FakeApiPlugin())]


def _make_args(**kwargs) -> Arguments:
    params = {
        'model': 'test-model',
        'url': 'http://127.0.0.1:8000/v1/chat/completions',
        'dataset': 'unit_parallel_dataset',
        'number': 3,
        'parallel': 1,
        'num_workers': 2,
    }
    params.update(kwargs)
    return Arguments(**params)


def _parse_perf_args(argv: List[str]) -> Arguments:
    parser = argparse.ArgumentParser()
    add_argument(parser)
    return Arguments.from_args(parser.parse_args(argv))


@pytest.mark.parametrize(('api', 'endpoint'), [
    ('openai', 'chat/completions'),
    ('responses', 'responses'),
    ('openai_embedding', 'embeddings'),
    ('embedding', 'embeddings'),
    ('openai_rerank', 'reranks'),
    ('rerank', 'reranks'),
    ('systemone', 'systemone'),
    ('autotrust', 'decide'),
])
def test_default_url_follows_api_in_cli_and_python(api: str, endpoint: str) -> None:
    cli = _parse_perf_args(['--model', 'test-model', '--api', api])
    python = Arguments(model='test-model', api=api)
    assert cli.url == python.url == f'http://127.0.0.1:8877/v1/{endpoint}'
    assert cli.apply_chat_template == python.apply_chat_template == (endpoint == 'chat/completions')


@pytest.mark.parametrize('endpoint', ['rerank', 'chat/completions'])
def test_rerank_keeps_an_explicit_endpoint(endpoint: str) -> None:
    url = f'http://127.0.0.1:8877/v1/{endpoint}'
    args = _parse_perf_args(['--model', 'test-model', '--api', 'rerank', '--url', url])
    assert args.url == Arguments(model='test-model', api='rerank', url=url).url == url


def test_overlap_exclusion_cli_flag_is_opt_in() -> None:
    argv = ['--model', 'test-model']
    assert not _parse_perf_args(argv).exclude_warmup_overlap
    assert _parse_perf_args(argv + ['--exclude-warmup-overlap']).exclude_warmup_overlap


def test_sweep_scalar_strings_are_normalized_to_lists() -> None:
    args = _make_args(number='10', parallel='2')

    assert args.number == [10]
    assert args.parallel == [2]

    args = _make_args(number='10', rate='5.0', open_loop=True)

    assert args.number == [10]
    assert args.rate == [5.0]


@pytest.mark.parametrize(('api', 'field'), [
    ('openai', 'max_tokens'),
    ('responses', 'max_output_tokens'),
    ('anthropic', 'max_tokens'),
])
def test_prompt_samples_max_tokens_per_request(api: str, field: str) -> None:
    args = Arguments(model='test-model', api=api, prompt='hi', number=2, warmup_num=1, max_tokens=[512, 2048])
    plugin = ApiRegistry.get_class(api)(args)

    async def collect() -> list[tuple[dict, bool]]:
        return [item async for item in get_requests(args, plugin)]

    with patch('evalscope.perf.multi_turn_args.random') as rng:
        rng.randint.side_effect = [512, 1024, 2048]
        requests = asyncio.run(collect())

    assert [(request[field], warmup) for request, warmup in requests] == [(512, True), (1024, False), (2048, False)]


def test_prompt_reuses_token_ids_for_warmup_replacements() -> None:
    args = Arguments(
        model='test-model', prompt='hi', number=1, warmup_num=1, exclude_warmup_overlap=True,
        max_tokens=[10, 20], tokenize_prompt=True, tokenizer_path='unused', apply_chat_template=False,
        extra_args={'ignore_eos': True, BODY_META_HEADERS: {'X-Test': 'value'}},
    )
    tokenizer = Mock()
    tokenizer.encode.side_effect = lambda *args, **kwargs: [1, 2, 3]
    plugin = ApiRegistry.get_class('openai')(args, tokenizer=tokenizer)

    async def collect() -> list[dict]:
        async with aclosing(get_requests(args, plugin)) as stream:
            first, _ = await anext(stream)
            plugin.extract_body_meta(first, {})
            return [first, (await anext(stream))[0], (await anext(stream))[0]]

    with patch('evalscope.perf.multi_turn_args.random') as rng:
        rng.randint.side_effect = [10, 15, 20]
        bodies = asyncio.run(collect())

    tokenizer.encode.assert_called_once()
    assert [body['max_tokens'] for body in bodies] == [10, 15, 20]
    assert BODY_META_HEADERS not in bodies[0]
    assert bodies[2][BODY_META_HEADERS] == {'X-Test': 'value'}
    assert all(body['prompt'] is bodies[0]['prompt'] and body['ignore_eos'] for body in bodies)


def test_prompt_keeps_extra_args_override_without_reloading_template(tmp_path: Path) -> None:
    template = tmp_path / 'query.json'
    template.write_text('{"instructions": "be brief"}', encoding='utf-8')
    args = Arguments(
        model='test-model', api='responses', prompt='hi', number=2, max_tokens=[10, 20],
        query_template=f'@{template}', extra_args={'max_output_tokens': 42},
    )
    plugin = ApiRegistry.get_class('responses')(args)

    async def collect() -> list[dict]:
        return [body async for body, _ in get_requests(args, plugin)]

    with patch.object(plugin, 'build_request', wraps=plugin.build_request) as build:
        bodies = asyncio.run(collect())

    build.assert_called_once()
    assert all(body['max_output_tokens'] == 42 and body['instructions'] == 'be brief' for body in bodies)


def test_parallel_dataset_generation_hook_preserves_order_and_warmup() -> None:
    DatasetRegistry.register('unit_parallel_dataset', _ParallelDatasetPlugin)
    args = _make_args(warmup_num=1)

    requests = asyncio.run(_collect_requests(args))

    assert _ParallelDatasetPlugin.last_workers == 2
    assert requests == [
        ({'payload': 'message-0'}, True),
        ({'payload': 'message-1'}, False),
        ({'payload': 'message-2'}, False),
        ({'payload': 'message-3'}, False),
    ]


def test_all_none_requests_abort_instead_of_hanging() -> None:
    """If build_request returns None for a whole dataset pass, get_requests must abort.

    Reproduces the residual #1565 risk: count never advances, so the serial cycle
    would otherwise spin forever without yielding.
    """
    DatasetRegistry.register('unit_serial_dataset', _SerialDatasetPlugin)
    args = _make_args(dataset='unit_serial_dataset', num_workers=0)

    async def _drain() -> None:
        async for _ in get_requests(args, _NoneApiPlugin()):
            pass

    with pytest.raises(ValueError, match='returned None for every one of'):
        asyncio.run(_drain())


def test_dataset_generation_worker_auto_respects_cpu_affinity(monkeypatch: MonkeyPatch) -> None:
    args = _make_args(number=512, num_workers=0)
    monkeypatch.setattr('evalscope.perf.utils.worker_util.os.sched_getaffinity', lambda _: {0, 1, 2, 3}, raising=False)

    workers = resolve_dataset_generation_workers(args, total_count=512, supports_parallel_generation=True)

    assert workers == 4


def test_dataset_generation_worker_auto_amortizes_small_runs(monkeypatch: MonkeyPatch) -> None:
    args = _make_args(number=127, num_workers=0)
    monkeypatch.setattr('evalscope.perf.utils.worker_util.os.sched_getaffinity', lambda _: set(range(128)), raising=False)

    workers = resolve_dataset_generation_workers(args, total_count=127, supports_parallel_generation=True)

    assert workers == 1


def test_dataset_generation_worker_auto_is_capped(monkeypatch: MonkeyPatch) -> None:
    args = _make_args(number=4096, num_workers=0)
    monkeypatch.setattr('evalscope.perf.utils.worker_util.os.sched_getaffinity', lambda _: set(range(128)), raising=False)

    workers = resolve_dataset_generation_workers(args, total_count=4096, supports_parallel_generation=True)

    assert workers == 32


def test_dataset_generation_workers_can_disable_parallel_path() -> None:
    args = _make_args(number=10, num_workers=1)

    workers = resolve_dataset_generation_workers(args, total_count=10, supports_parallel_generation=True)

    assert workers == 1


def test_multi_turn_num_workers_is_promoted_to_top_level() -> None:
    args = Arguments(
        model='test-model',
        url='http://127.0.0.1:8000/v1/chat/completions',
        dataset='unit_parallel_dataset',
        number=3,
        parallel=1,
        multi_turn_args={'num_workers': 3},
    )

    assert args.num_workers == 3


def test_top_level_num_workers_takes_precedence_over_multi_turn_value() -> None:
    args = _make_args(num_workers=0, multi_turn_args={'num_workers': 3})

    assert args.num_workers == 0


def test_apply_chat_template_boolean_cli_flags() -> None:
    default_args = _parse_perf_args(['--model', 'test-model', '--url', 'http://127.0.0.1:8000/v1/completions'])
    enabled_args = _parse_perf_args([
        '--model',
        'test-model',
        '--url',
        'http://127.0.0.1:8000/v1/completions',
        '--apply-chat-template',
    ])
    disabled_args = _parse_perf_args([
        '--model',
        'test-model',
        '--url',
        'http://127.0.0.1:8000/v1/chat/completions',
        '--no-apply-chat-template',
    ])

    assert default_args.apply_chat_template is False
    assert enabled_args.apply_chat_template is True
    assert disabled_args.apply_chat_template is False


def test_tokenize_prompt_preserves_chat_template_default_before_redirect() -> None:
    args = _make_args(
        tokenize_prompt=True,
        tokenizer_path='dummy-tokenizer',
    )

    assert args.url == 'http://127.0.0.1:8000/v1/completions'
    assert args.apply_chat_template is True


def test_random_dataset_parallel_uses_spawn_context() -> None:
    assert _get_random_generation_context().get_start_method() == 'spawn'


def test_random_dataset_auto_parallel_requires_large_long_prompt_work() -> None:
    short_plugin = _make_random_plugin(_make_args(
        dataset='random', number=512, num_workers=0,
        min_prompt_length=64, max_prompt_length=64, tokenize_prompt=False,
    ))
    mid_plugin = _make_random_plugin(_make_args(
        dataset='random', number=512, num_workers=0,
        min_prompt_length=2048, max_prompt_length=2048, tokenize_prompt=False,
    ))
    small_long_plugin = _make_random_plugin(_make_args(
        dataset='random', number=128, num_workers=0,
        min_prompt_length=8192, max_prompt_length=8192, tokenize_prompt=False,
    ))
    large_long_plugin = _make_random_plugin(_make_args(
        dataset='random', number=512, num_workers=0,
        min_prompt_length=8192, max_prompt_length=8192, tokenize_prompt=False,
    ))
    explicit_plugin = _make_random_plugin(_make_args(
        dataset='random', number=512, num_workers=2,
        min_prompt_length=64, max_prompt_length=64, tokenize_prompt=False,
    ))

    assert not short_plugin.supports_parallel_message_generation()
    assert not mid_plugin.supports_parallel_message_generation()
    assert not small_long_plugin.supports_parallel_message_generation()
    assert large_long_plugin.supports_parallel_message_generation()
    assert explicit_plugin.supports_parallel_message_generation()


def test_random_dataset_serial_generation_uses_item_local_seeds(monkeypatch: MonkeyPatch) -> None:
    def fake_gen_prompt(tokenizer, token_sequence, target_token_len, add_special_tokens, allowed_tokens, rng=None):
        """Return a prompt that embeds the item-local random sequence."""
        assert rng is not None
        prompt = f'{target_token_len}-{rng.randint(0, 100000)}'
        return prompt, token_sequence, 0

    monkeypatch.setattr(
        'evalscope.perf.plugin.datasets.random_dataset.gen_prompt_decode_to_target_len',
        fake_gen_prompt,
    )

    args = _make_args(
        dataset='random',
        number=8,
        num_workers=1,
        min_prompt_length=4,
        max_prompt_length=4,
        apply_chat_template=False,
        tokenize_prompt=False,
    )

    np.random.seed(123)
    serial_plugin = _make_random_plugin(args)
    serial = list(serial_plugin.build_messages())

    np.random.seed(123)
    expected_plugin = _make_random_plugin(args)
    plan = expected_plugin._create_generation_plan(args.total_count, include_seeds=True)
    expected = [
        expected_plugin._build_random_message(input_len, offset, index, seed)[0]
        for index, input_len, offset, seed in expected_plugin._iter_generation_plan(plan)
    ]

    assert serial == expected


def test_random_parallel_generation_local_rng_is_reproducible_and_isolated() -> None:
    args = _make_args(
        dataset='random', number=4, num_workers=1, min_prompt_length=4,
        max_prompt_length=4, tokenize_prompt=True, tokenizer_path='test-tokenizer',
    )
    plugin = _make_random_plugin(args)
    np.random.seed(123)
    state_before = np.random.get_state()

    first = plugin.build_messages_parallel(4, workers=1, rng=np.random.RandomState(7))
    second = plugin.build_messages_parallel(4, workers=1, rng=np.random.RandomState(7))

    assert first == second
    state_after = np.random.get_state()
    assert state_after[0] == state_before[0]
    np.testing.assert_array_equal(state_after[1], state_before[1])
    assert state_after[2:] == state_before[2:]


@pytest.mark.parametrize('prefix_count', [1, 3])
def test_seeded_replenishment_preserves_random_stream_and_prefix_rotation(
    monkeypatch: MonkeyPatch, prefix_count: int
) -> None:
    args = _make_args(
        dataset='random', number=4, warmup_num=1, parallel=4, seed=42, num_workers=1,
        prefix_count=prefix_count, prefix_length=1 if prefix_count > 1 else 0,
        min_prompt_length=4, max_prompt_length=4, tokenize_prompt=True, tokenizer_path='test-tokenizer',
        exclude_warmup_overlap=True,
    )
    args = args.model_copy(update={'number': 4, 'parallel': 4})
    plugin = _make_random_plugin(args)
    plugin.prefix_pool = [[100 + index] for index in range(prefix_count)] if prefix_count > 1 else [[]]
    monkeypatch.setattr(DatasetRegistry, 'get_class', lambda _: lambda args: plugin)

    async def collect() -> list:
        np.random.seed(args.seed)
        stream = get_requests(args, _FakeApiPlugin())
        try:
            return [(await anext(stream))[0]['payload'] for _ in range(13)]
        finally:
            await stream.aclose()

    state = np.random.get_state()
    try:
        prompts = asyncio.run(collect())
        assert prompts == asyncio.run(collect())
    finally:
        np.random.set_state(state)
    if prefix_count > 1:
        assert [prompt[0] - 100 for prompt in prompts] == [index % prefix_count for index in range(13)]
    else:
        assert prompts[5] != prompts[0]


def test_replacement_iterator_matches_legacy_batches() -> None:
    args = _make_args(
        dataset='random', prefix_count=10, prefix_length=1, tokenize_prompt=True,
        min_prompt_length=3, max_prompt_length=7, seed=42, tokenizer_path='test-tokenizer',
    ).model_copy(update={'number': 17, 'parallel': 8})
    plugin = _make_random_plugin(args)
    plugin.prefix_pool = [[100 + i] for i in range(10)]
    rng = np.random.RandomState(np.random.SeedSequence(42, spawn_key=(0,)).generate_state(4))
    expected = []
    for index in (17, 27, 37):
        expected.extend(plugin.build_messages_parallel(10, 1, rng, start_index=index))

    stream = plugin.replacement_messages(17, threading.Event())
    reserve = list(islice(stream, 16))
    overflow = list(islice(stream, 14))
    assert reserve + overflow == expected
    assert [p[0] for p in expected] == [100 + i % 10 for i in range(17, 47)]
