"""Unit tests for perf ``Arguments`` validation guards.

Covers three previously missing validations:
- ``--open-loop --multi-turn``: used to be accepted silently; open-loop then
  forced ``parallel=[-1]`` so the multi-turn strategy spawned zero workers and
  the run produced no requests at all.
- ``--parallel <= 0`` (closed loop): used to reach the strategy and crash
  opaquely ('Set of Tasks/Futures is empty' / 'Semaphore initial value must be
  >= 0').
- ``--log-every-n-query 0``: used to cause a ZeroDivisionError in the metrics
  consumer's modulo; now coerced to 1 like the other count-type knobs.
"""
import pytest

from evalscope.perf.arguments import Arguments


def _args(**kwargs) -> Arguments:
    return Arguments(model='test-model', url='http://localhost:8080/v1/chat/completions', **kwargs)


class TestOpenLoopMultiTurnRejected:

    def test_open_loop_with_multi_turn_raises(self):
        with pytest.raises(ValueError, match='not supported in open-loop'):
            _args(open_loop=True, multi_turn=True, rate=1.0, number=2)

    def test_multi_turn_closed_loop_still_accepted(self):
        args = _args(multi_turn=True, parallel=2, number=2)
        assert args.multi_turn is True

    def test_open_loop_single_turn_still_accepted(self):
        args = _args(open_loop=True, rate=1.0, number=2)
        assert args.parallel == [-1]  # unbounded concurrency marker stays intact


class TestParallelPositivity:

    @pytest.mark.parametrize('parallel', [0, -1, -5])
    def test_non_positive_parallel_rejected(self, parallel):
        with pytest.raises(ValueError, match='--parallel values must be > 0'):
            _args(parallel=parallel)

    @pytest.mark.parametrize('parallel', [1, 4, [8]])
    def test_positive_parallel_accepted(self, parallel):
        assert _args(parallel=parallel).parallel == ([parallel] if isinstance(parallel, int) else parallel)

    def test_positive_parallel_sweep_accepted(self):
        assert _args(parallel=[1, 2], number=[10, 10]).parallel == [1, 2]

    def test_zero_inside_sweep_rejected(self):
        with pytest.raises(ValueError, match='--parallel values must be > 0'):
            _args(parallel=[1, 0, 2], number=[1, 1, 1])

    def test_open_loop_parallel_marker_not_affected(self):
        # Open-loop mode force-sets parallel=[-1] internally; the positivity
        # rule applies only to closed-loop sweeps.
        args = _args(open_loop=True, rate=1.0, number=2)
        assert args.parallel == [-1]


class TestLogEveryNQuery:

    @pytest.mark.parametrize('value', [0, -3])
    def test_non_positive_is_coerced_to_one(self, value):
        assert _args(log_every_n_query=value).log_every_n_query == 1

    def test_positive_value_preserved(self):
        assert _args(log_every_n_query=50).log_every_n_query == 50

    def test_default_preserved(self):
        assert _args().log_every_n_query == 100


class TestModelIdFromPath:

    @pytest.mark.parametrize('model', ['/models/Qwen2.5-7B-Instruct', '/models/Qwen2.5-7B-Instruct/'])
    def test_model_id_ignores_a_trailing_separator(self, model):
        args = Arguments(model=model, url='http://localhost:8080/v1/chat/completions')
        assert args.model_id == 'Qwen2.5-7B-Instruct'


class TestMinTokensValidation:
    """``--min-tokens`` used to be forwarded to the API verbatim without any validation.

    A negative value, or one larger than the (upper bound of) ``--max-tokens``,
    describes an impossible request: the server rejects it with an opaque 400, or
    silently clamps it, so the run appears to succeed while ``min_tokens`` has no
    effect. Fail fast at argument-parsing time instead.
    """

    @pytest.mark.parametrize('min_tokens', [-1, -100])
    def test_negative_min_tokens_rejected(self, min_tokens):
        with pytest.raises(ValueError, match='--min-tokens must be >= 0'):
            _args(min_tokens=min_tokens, max_tokens=2048)

    def test_min_tokens_greater_than_max_tokens_rejected(self):
        with pytest.raises(ValueError, match=r'--min-tokens \(4096\) must be <= the upper bound of --max-tokens'):
            _args(min_tokens=4096, max_tokens=1024)

    def test_min_tokens_greater_than_default_max_tokens_rejected(self):
        # ``max_tokens`` defaults to 2048, so a lone ``min_tokens=4096`` is impossible.
        with pytest.raises(ValueError, match='--min-tokens'):
            _args(min_tokens=4096)

    @pytest.mark.parametrize('min_tokens,max_tokens', [(0, 0), (128, 256), (2048, 2048)])
    def test_valid_min_tokens_accepted(self, min_tokens, max_tokens):
        args = _args(min_tokens=min_tokens, max_tokens=max_tokens)
        assert args.min_tokens == min_tokens

    def test_min_tokens_within_max_tokens_range_accepted(self):
        # ``max_tokens`` may be a [min, max] range; ``min_tokens`` only needs to fit the upper bound.
        args = _args(min_tokens=150, max_tokens=[100, 200])
        assert args.min_tokens == 150

    def test_min_tokens_above_max_tokens_range_rejected(self):
        with pytest.raises(ValueError, match=r'--min-tokens \(250\) must be <= the upper bound of --max-tokens \(200\)'):
            _args(min_tokens=250, max_tokens=[100, 200])

    def test_min_tokens_none_preserved(self):
        assert _args().min_tokens is None
