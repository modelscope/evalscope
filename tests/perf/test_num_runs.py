"""Independent repetitions of closed- and open-loop perf sweeps."""

import argparse
from pathlib import Path
from unittest.mock import patch

import pytest

from evalscope.perf.arguments import Arguments, add_argument
from evalscope.perf.main import run_perf_benchmark
from evalscope.perf.utils.report import perf_charts
from evalscope.perf.utils.report.perf_data import RunLoader


def test_num_runs_cli_and_defaults() -> None:
    parser = argparse.ArgumentParser()
    add_argument(parser)
    assert Arguments.from_args(parser.parse_args(['--model', 'test'])).num_runs == 1
    args = Arguments.from_args(parser.parse_args(['--model', 'test', '--num-runs', '3']))
    assert args.num_runs == 3


@pytest.mark.parametrize('count', [0, -1])
def test_invalid_count(count: int) -> None:
    with pytest.raises(ValueError, match='--num-runs'):
        Arguments(model='test', num_runs=count)


def test_repetitions_are_exclusive_to_ordinary_sweeps() -> None:
    with pytest.raises(ValueError, match='--sla-num-runs'):
        Arguments(model='test', num_runs=2, sla_auto_tune=True, sla_params=[{'tps': 'max'}])
    with pytest.raises(ValueError, match='--scenario'):
        Arguments(model='test', num_runs=2, scenario='agentx')


@pytest.mark.parametrize('open_loop', [False, True])
@pytest.mark.parametrize('count', [1, 3])
def test_sweep_order_and_isolation(tmp_path: Path, count: int, open_loop: bool) -> None:
    levels = [2 ** i for i in range(9)]
    dimension = 'rate' if open_loop else 'parallel'
    args = Arguments(
        model='test', open_loop=open_loop, **{dimension: levels}, number=[2 * n for n in levels],
        num_runs=count, outputs_dir=str(tmp_path), dataset_offset=5, sleep_interval=7,
    )
    calls = []

    def runner(config: Arguments, output_path: str) -> dict:
        value = getattr(config, dimension)
        relative = Path(output_path).relative_to(args.outputs_dir).as_posix()
        calls.append((value, config.number, config.dataset_offset, relative))
        assert Path(output_path).is_dir()
        assert config.headers == {}
        config.headers['local'] = 'changed'
        return {f'{dimension}_{value}_number_{config.number}': {'metrics': len(calls)}}

    with (
        patch('evalscope.perf.main.run_one_benchmark', side_effect=runner),
        patch('evalscope.perf.main.time.sleep') as sleep,
        patch('evalscope.perf.main.print_summary'),
        patch('evalscope.perf.main.gen_perf_html_report'),
        patch('evalscope.perf.main.make_tracker') as tracker,
    ):
        results = run_perf_benchmark(args)

    expected = []
    offset = 5
    for n in levels:
        value = float(n) if open_loop else n
        for index in range(1, count + 1):
            suffix = f'/run_{index}' if count > 1 else ''
            expected.append((value, 2 * n, offset, f'{dimension}_{value}_number_{2 * n}{suffix}'))
            offset += 2 * n
    assert calls == expected
    assert list(results) == [row[-1].replace('/', '_') for row in expected]
    assert [entry['metrics'] for entry in results.values()] == list(range(1, len(expected) + 1))
    assert tracker.call_args.kwargs['total_count'] == sum(levels) * 2 * count
    assert sleep.call_count == len(expected) - 1
    sleep.assert_called_with(7)


@pytest.mark.parametrize('separator', ['/', '_'])
def test_numeric_order_and_separate_curves(tmp_path: Path, separator: str) -> None:
    for p in (1, 2):
        for index in ('1', '2', '10', '0', '-1', '2x'):
            run = tmp_path / f'parallel_{p}_number_10{separator}run_{index}'
            run.mkdir(parents=True)
            (run / 'benchmark_summary.json').write_text('{}')
    runs = RunLoader.load_all(str(tmp_path))
    assert [run.run_index for run in runs] == [1, 2, 10, 1, 2, 10]
    for i, run in enumerate(runs):
        run.summary.request_throughput = i
    with patch.object(perf_charts.ChartBuilder, 'line', return_value='chart') as line:
        perf_charts.build_rps_chart(runs)
    traces = line.call_args.args[0]
    assert [t['name'] for t in traces] == ['RPS / Run 1', 'RPS / Run 2', 'RPS / Run 10']
    assert [t['y'] for t in traces] == [[0, 3], [1, 4], [2, 5]]
    assert all(t['x'] == [1, 2] for t in traces)
