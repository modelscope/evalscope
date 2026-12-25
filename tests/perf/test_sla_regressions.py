import json
import pickle
import sqlite3
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pytest

from evalscope.perf.arguments import Arguments
from evalscope.perf.main import run_perf_benchmark, start_app
from evalscope.perf.sla.sla_run import (
    SLAResult,
    check_sla,
    format_run_statistics,
    format_sla_tables,
    get_metric_values,
    parse_sla_params,
    run_sla_auto_tune,
)
from evalscope.perf.utils.benchmark_util import BenchmarkData, MetricsAccumulator
from evalscope.perf.utils.db_util import create_result_table, get_percentile_results, insert_benchmark_data
from evalscope.perf.utils.perf_constants import Metrics, PercentileMetrics
from evalscope.perf.utils.perf_models import BenchmarkSummary, PercentileResult


def _result(value: float, succeeded: int = 4, total: int = 4, percentile: bool = True) -> dict:
    result = {
        'metrics': {
            Metrics.TOTAL_REQUESTS: total,
            Metrics.SUCCEED_REQUESTS: succeeded,
            Metrics.FAILED_REQUESTS: total - succeeded,
            Metrics.AVERAGE_LATENCY: value,
            Metrics.OUTPUT_TOKEN_THROUGHPUT: value,
        },
        'percentiles': {PercentileMetrics.PERCENTILES: ['99%'], PercentileMetrics.LATENCY: [value]},
    }
    if percentile:
        result['percentiles'][PercentileMetrics.TTFT] = [value]
    return result


def _tune(values: dict, criteria: list, start: int = 1, runs: int = 1, api: str = 'openai') -> SLAResult:
    with TemporaryDirectory() as output_dir:
        args = Arguments(
            model='mock',
            api=api,
            outputs_dir=output_dir,
            sla_auto_tune=True,
            sla_params=criteria,
            sla_lower_bound=min(values),
            sla_upper_bound=max(values),
            sla_num_runs=runs,
            sleep_interval=0,
            parallel=start,
        )

        def runner(run_args: Arguments, _output_path: str) -> dict:
            result = values[run_args.parallel]
            return {'run': result() if callable(result) else result}

        result = run_sla_auto_tune(args, runner)
        with open(f'{output_dir}/sla_summary.json', encoding='utf-8') as summary_file:
            on_disk = json.load(summary_file)
        # Compare as JSON text: a percentile with no samples is NaN, which never equals itself.
        assert json.dumps(dict(result), sort_keys=True) == json.dumps(on_disk, sort_keys=True)
        assert all(set(value) == {'metrics', 'percentiles'} for value in on_disk.values())
        return result


def test_missing_percentile_fails_without_turning_into_zero() -> None:
    missing = _result(0.0, percentile=False)
    assert 'p99_ttft' not in get_metric_values(missing)
    assert not check_sla(missing, parse_sla_params([{'p99_ttft': '<=10ms'}]))
    assert get_metric_values(_result(0.0))['p99_ttft'] == 0.0
    assert check_sla(_result(0.0), parse_sla_params([{'p99_ttft': '<=10ms'}]))


@pytest.mark.parametrize(('field', 'name'), [(PercentileMetrics.TTFT, 'p99_ttft'), (PercentileMetrics.TPOT, 'p99_tpot')])
def test_later_repeat_without_measurement_keeps_percentile_out_of_saved_result(field: str, name: str) -> None:
    measured, missing = _result(5.0), _result(5.0, percentile=False)
    measured['percentiles'][field] = [5.0]
    runs = iter([measured, missing])
    rules = [{name: '<=10ms'}]
    result = _tune({1: lambda: next(runs)}, rules, runs=2)

    assert result.selections[0].selected_value is None
    assert name not in get_metric_values(result['parallel_1'])
    assert not check_sla(result['parallel_1'], parse_sla_params(rules))


def _streamed_run(replies: list[tuple[int, float]]) -> dict:
    accumulator = MetricsAccumulator(concurrency=1)
    for start, (tokens, decode_seconds) in enumerate(replies):
        latency = 0.125 + decode_seconds
        accumulator.update(
            BenchmarkData(
                start_time=start, completed_time=start + latency, success=True, is_stream=True,
                first_chunk_latency=0.125, query_latency=latency, prompt_tokens=10, completion_tokens=tokens,
            ),
            api_plugin=None,
        )
    summary = BenchmarkSummary.from_dict(accumulator.to_result().create_message(api_type='openai'))
    return {'metrics': summary.to_dict(), 'percentiles': {}}


@pytest.mark.parametrize(
    ('replies', 'expected_ms', 'selected'),
    [
        ([(1, 0.0), (1, 0.0)], None, None),
        ([(1, 0.0), (2, 0.040)], 40.0, None),
        ([(2, 0.0), (2, 0.0)], 0.0, 1),
    ],
)
def test_streamed_avg_tpot_sla(
    replies: list[tuple[int, float]], expected_ms: float | None, selected: int | None
) -> None:
    run = _streamed_run(replies)
    criteria = [{'avg_tpot': '<=1ms'}]
    assert check_sla(run, parse_sla_params(criteria)) is (selected is not None)
    assert get_metric_values(run).get('avg_tpot') == expected_ms
    assert _tune({1: run}, criteria).selections[0].selected_value == selected


@pytest.mark.parametrize('missing_first', [False, True])
def test_repeated_tpot_probe_requires_a_measurement_in_every_run(missing_first: bool) -> None:
    measured, missing = _streamed_run([(2, 0.0)]), _streamed_run([(1, 0.0)])
    runs = iter([missing, measured] if missing_first else [measured, missing])
    criteria = [{'avg_tpot': '<=1ms'}]
    result = _tune({1: lambda: next(runs)}, criteria, runs=2)
    assert result.selections[0].selected_value is None
    assert not check_sla(next(iter(result.values())), parse_sla_params(criteria))


def test_repeated_probe_preserves_other_optional_metric_averages() -> None:
    measured, missing = _streamed_run([(2, 0.0)]), _streamed_run([(1, 0.0)])
    measured['metrics'][Metrics.AVERAGE_PD_HANDOFF_LATENCY] = 20.0
    runs = iter([measured, missing])
    result = _tune({1: lambda: next(runs)}, [{'avg_latency': '<=1s'}], runs=2)
    assert result.selections[0].selected_value == 1
    metrics = result['parallel_1']['metrics']
    assert Metrics.AVERAGE_TIME_PER_OUTPUT_TOKEN not in metrics
    assert metrics[Metrics.AVERAGE_PD_HANDOFF_LATENCY] == 10.0


def test_one_missing_run_fails_the_pressure_point_and_keeps_exact_counts() -> None:
    attempts = iter((_result(0.04), _result(0.04, succeeded=3), _result(0.04, percentile=False)))
    result = _tune({1: lambda: next(attempts)}, [{'p99_ttft': '<=50ms'}], runs=3)
    probe = result.probes[0]
    assert (probe.succeeded_requests, probe.total_requests) == (11, 12)
    assert not probe.valid
    assert 'run 3: missing or non-finite p99_ttft' in probe.reasons
    assert result.selections[0].selected_value is None
    assert '11/12' in format_sla_tables(result)


@pytest.mark.parametrize(('runs', 'warning_count'), [(1, 1), (2, 1), (3, 1), (5, 0)])
def test_repeated_run_warning_and_statistics_table(runs: int, warning_count: int) -> None:
    with patch('evalscope.perf.sla.sla_run.logger.warning') as warn:
        result = _tune({1: _result(0.01), 2: _result(0.02)}, [{'avg_latency': '<=30ms'}], runs=runs)

    assert len(result.probes) == 2
    warnings = [call.args[0] for call in warn.call_args_list if '--sla-num-runs=' in call.args[0]]
    assert len(warnings) == warning_count
    assert all(f'--sla-num-runs={runs}' in message and '95%' not in message for message in warnings)

    table = format_run_statistics(result)
    assert bool(table) == (runs >= 2)
    if runs >= 2:
        rows = [line.split('|')[1:-1] for line in table.splitlines()[2:]]
        assert len(rows) == 2
        assert all('±' in row[2] for row in rows)
        assert all(row[3].strip() == '-' if runs == 2 else row[3].strip().startswith('[') for row in rows)


def test_failed_requests_exclude_only_that_pressure_from_run_statistics() -> None:
    attempts = iter((_result(0.02), _result(0.02, succeeded=3), _result(0.02)))
    result = _tune({1: _result(0.01), 2: lambda: next(attempts)}, [{'avg_latency': '<=30ms'}], runs=3)

    eligible, failed = result.probes
    assert eligible.statistics['avg_latency'].n == 3
    assert not failed.request_gate_passed
    assert not failed.statistics
    assert result.selections[0].selected_value == 1
    assert '11/12' in format_sla_tables(result)
    assert len(format_run_statistics(result).splitlines()) == 3


@pytest.mark.parametrize('criterion', [{'tps': 'max'}, {'avg_latency': '<=1s'}, {'success_rate': '>=95%'}])
@pytest.mark.parametrize('missing_total', [False, True])
def test_unusable_request_counts_cannot_pass_on_other_runs_counts(criterion: dict, missing_total: bool) -> None:
    unusable = _result(0.04, succeeded=0, total=0)
    if missing_total:
        del unusable['metrics'][Metrics.TOTAL_REQUESTS]
    attempts = iter((_result(0.04), unusable))
    result = _tune({1: lambda: next(attempts)}, [criterion], runs=2)
    probe = result.probes[0]
    assert (probe.succeeded_requests, probe.total_requests) == (4, 4)
    assert not probe.request_gate_passed
    assert not probe.valid
    assert not probe.group_passes['1']
    assert result.selections[0].selected_value is None


def test_success_rate_uses_total_counts_and_only_relaxes_its_group() -> None:
    attempts = iter((_result(0.04, succeeded=98, total=100), _result(0.04, succeeded=1, total=2)))
    result = _tune({1: lambda: next(attempts)}, [{'avg_latency': '<=1s'}, {'success_rate': '>=95%'}], runs=2)

    probe = result.probes[0]
    assert probe.metric_values['success_rate'] == probe.success_rate == pytest.approx(99 / 102 * 100)
    assert not probe.request_gate_passed
    assert probe.valid
    assert probe.group_passes == {'1': False, '2': True}
    assert probe.statistics['success_rate'].n == 2
    assert [selection.selected_value for selection in result.selections] == [None, 1]
    assert '99/102' in format_sla_tables(result)


def _latency_run(latency: float, *, succeeded: int, total: int) -> dict:
    accumulator = MetricsAccumulator(concurrency=2)
    for i in range(total):
        accumulator.update(
            BenchmarkData(
                start_time=i, completed_time=i + latency, success=i < succeeded, is_stream=True,
                query_latency=latency, first_chunk_latency=latency / 2, prompt_tokens=2, completion_tokens=2,
            ),
            api_plugin=None,
        )
    return {'metrics': BenchmarkSummary.from_dict(accumulator.to_result().create_message()), 'percentiles': {}}


@pytest.mark.parametrize('failed_first', [False, True])
def test_all_failed_round_cannot_lower_latency_and_raise_selected_concurrency(failed_first: bool) -> None:
    fast = _latency_run(0.05, succeeded=2, total=2)
    slow = _latency_run(0.2, succeeded=4, total=4)
    failed = _latency_run(0.2, succeeded=0, total=4)
    rounds = iter([failed] + [slow] * 9 if failed_first else [slow] * 9 + [failed])
    latency_rule = {'success_rate': '>=90%', 'avg_latency': '<=100ms'}
    ttft_rule = {'success_rate': '>=90%', 'avg_ttft': '<=150ms'}
    result = _tune({1: fast, 2: lambda: next(rounds)}, [latency_rule, ttft_rule], runs=10)

    assert [selection.selected_value for selection in result.selections] == [1, 2]
    high = result.probes[1]
    assert (high.succeeded_requests, high.total_requests) == (36, 40)
    assert high.metric_values == pytest.approx({'success_rate': 90.0, 'avg_latency': 0.2, 'avg_ttft': 100.0})
    assert high.statistics['avg_latency'].n == high.statistics['avg_ttft'].n == 9
    assert high.statistics['success_rate'].n == 10
    saved = result['parallel_2']
    assert get_metric_values(saved)['avg_latency'] == pytest.approx(0.2)
    assert get_metric_values(saved)['avg_ttft'] == 100.0
    assert not check_sla(saved, parse_sla_params([latency_rule]))
    assert check_sla(saved, parse_sla_params([ttft_rule]))


@pytest.mark.parametrize('metric', ['avg_latency', 'avg_ttft'])
def test_zero_success_has_no_timing_but_measured_zero_is_valid(metric: str) -> None:
    failed = _latency_run(0.2, succeeded=0, total=2)
    criteria = [{'success_rate': '>=0%', metric: '<=0ms'}]
    assert not check_sla(failed, parse_sla_params(criteria))
    assert check_sla(failed, parse_sla_params([{'success_rate': '>=0%'}]))
    assert check_sla(_latency_run(0.0, succeeded=1, total=2), parse_sla_params(criteria))
    result = _tune({1: failed}, criteria)
    assert result.selections[0].selected_value is None
    assert metric not in get_metric_values(result['parallel_1'])
    assert get_metric_values(result['parallel_1'])['rps'] == 0.0


def test_failed_repeat_contributes_zero_throughput_to_selection_and_saved_summary() -> None:
    measured, failed = _result(0.2), _result(0.2, succeeded=0)
    measured['metrics'][Metrics.OUTPUT_TOKEN_THROUGHPUT] = 50
    failed['metrics'][Metrics.OUTPUT_TOKEN_THROUGHPUT] = -1
    runs = iter([measured, failed])
    rules = [{'success_rate': '>=50%', 'tps': '>=25'}]
    result = _tune({1: lambda: next(runs)}, rules, runs=2)
    assert result.selections[0].selected_value == 1
    assert get_metric_values(result['parallel_1'])['tps'] == 25


def test_missing_latency_in_a_successful_run_stays_missing_in_the_summary() -> None:
    missing = _result(0.1)
    del missing['metrics'][Metrics.AVERAGE_LATENCY]
    rounds = iter([_result(0.1), missing])
    criteria = [{'success_rate': '>=90%', 'avg_latency': '<=100ms'}]
    result = _tune({1: lambda: next(rounds)}, criteria, runs=2)
    assert result.selections[0].selected_value is None
    assert not check_sla(result['parallel_1'], parse_sla_params(criteria))


def _measured_run(latency: float, *, succeeded: int, total: int, tokens: int = 2) -> dict:
    accumulator = MetricsAccumulator(concurrency=2)
    with TemporaryDirectory() as output_dir:
        db = f'{output_dir}/benchmark.db'
        with sqlite3.connect(db) as con:
            create_result_table(con.cursor())
            for i in range(total):
                data = BenchmarkData(
                    start_time=i, completed_time=i + latency, success=i < succeeded, is_stream=True,
                    query_latency=latency, first_chunk_latency=latency / 2, prompt_tokens=2, completion_tokens=tokens,
                )
                accumulator.update(data, api_plugin=None)
                insert_benchmark_data(con.cursor(), data)
        percentiles = get_percentile_results(db)
    summary = BenchmarkSummary.from_dict(accumulator.to_result().create_message())
    return {'metrics': summary, 'percentiles': percentiles}


@pytest.mark.parametrize('failed_first', [False, True])
@pytest.mark.parametrize(
    ('metric', 'rule', 'expected'),
    [
        ('p99_latency', '<=300ms', 0.2),
        ('p95_latency', '<=300ms', 0.2),
        ('p99_ttft', '<=150ms', 100.0),
        ('p50_ttft', '<=150ms', 100.0),
        ('p99_tpot', '<=150ms', 100.0),
        ('avg_tpot', '<=150ms', 100.0),
    ],
)
def test_all_failed_round_does_not_hide_response_times_accepted_by_success_rate(
    failed_first: bool, metric: str, rule: str, expected: float
) -> None:
    fast = _measured_run(0.05, succeeded=2, total=2)
    slow = _measured_run(0.2, succeeded=4, total=4)
    failed = _measured_run(0.2, succeeded=0, total=4)
    assert metric not in get_metric_values(failed)
    rounds = iter([failed] + [slow] * 9 if failed_first else [slow] * 9 + [failed])
    criteria = [{'success_rate': '>=90%', metric: rule}]
    result = _tune({1: fast, 2: lambda: next(rounds)}, criteria, runs=10)

    assert result.selections[0].selected_value == 2
    high = result.probes[1]
    assert high.metric_values == pytest.approx({'success_rate': 90.0, metric: expected})
    assert high.statistics[metric].n == 9
    assert high.statistics['success_rate'].n == 10
    saved = result['parallel_2']
    assert get_metric_values(saved)[metric] == pytest.approx(expected)
    assert check_sla(saved, parse_sla_params(criteria))


def test_responding_run_without_tpot_still_fails_next_to_an_all_failed_round() -> None:
    measured = _measured_run(0.2, succeeded=4, total=4)
    one_token = _measured_run(0.2, succeeded=4, total=4, tokens=1)
    rounds = iter([_measured_run(0.2, succeeded=0, total=4), one_token] + [measured] * 8)
    criteria = [{'success_rate': '>=90%', 'avg_tpot': '<=150ms'}, {'success_rate': '>=90%', 'p99_tpot': '<=150ms'}]
    result = _tune({1: lambda: next(rounds)}, criteria, runs=10)

    assert [selection.selected_value for selection in result.selections] == [None, None]
    saved = result['parallel_1']
    assert {'avg_tpot', 'p99_tpot'}.isdisjoint(get_metric_values(saved))
    assert not check_sla(saved, parse_sla_params(criteria))


@pytest.mark.parametrize(('total', 'succeeded'), [(10, -1), (10, 11), (10, None)])
def test_success_rate_requires_valid_counts(total: int, succeeded: int | None) -> None:
    result = _result(0.04)
    result['metrics'].update({Metrics.TOTAL_REQUESTS: total, Metrics.SUCCEED_REQUESTS: succeeded})
    assert not check_sla(result, parse_sla_params([{'success_rate': '>=0%'}]))


def test_success_rate_optimization_uses_the_same_eligibility_as_the_report() -> None:
    values = {n: _result(0.04, succeeded=succeeded, total=100) for n, succeeded in enumerate((85, 95, 90), start=1)}
    result = _tune(values, [{'success_rate': 'max'}], start=2)

    assert result.selections[0].selected_value == 2
    assert result.selections[0].observed_metric == 95.0
    assert all(probe.valid and probe.group_passes['1'] for probe in result.probes)


def test_optimization_searches_below_a_failed_start() -> None:
    values = {n: _result(40.0 if n == 1 else 50.0, succeeded=4 if n <= 2 else 0) for n in range(1, 9)}
    result = _tune(values, [{'tps': 'max'}], start=4)
    assert result.selections[0].selected_value == 2
    assert {probe.value for probe in result.probes} >= {1, 2, 4}


def test_optimization_finds_the_single_peak_and_preserves_probe_order() -> None:
    throughputs = (1, 2, 2.5, 3, 5, 4, 3, 2)
    result = _tune({n: _result(throughputs[n - 1]) for n in range(1, 9)}, [{'tps': 'max'}])
    assert result.selections[0].selected_value == 5
    assert result.selections[0].observed_metric == 5
    assert result.selections[0].status == 'best_observed'
    assert len({probe.value for probe in result.probes}) == len(result.probes)


def test_optimization_can_search_left_of_a_valid_start() -> None:
    values = (1, 5, 4, 3, 2, 1)
    result = _tune({n: _result(values[n - 1]) for n in range(1, 7)}, [{'tps': 'max'}], start=4)
    assert result.selections[0].selected_value == 2


def test_optimization_follows_a_plateau_to_a_later_peak() -> None:
    values = (1, 1, 1, 2, 3)
    result = _tune({n: _result(value) for n, value in enumerate(values, 1)}, [{'tps': 'max'}], start=2)
    assert result.selections[0].selected_value == 5


def test_optimization_checks_a_skipped_interval_between_equal_scores() -> None:
    values = (1, 2, 3, 10) + (9,) * 16
    result = _tune({n: _result(value) for n, value in enumerate(values, 1)}, [{'tps': 'max'}])
    assert result.selections[0].selected_value == 4


def test_optimization_checks_both_sides_of_a_binary_search_tie() -> None:
    values = (1, 2) + (3,) * 11 + (10, 9, 5, 2)
    result = _tune({n: _result(value) for n, value in enumerate(values, 1)}, [{'tps': 'max'}])
    assert result.selections[0].selected_value == 14


def test_minimum_search_finds_an_interior_value() -> None:
    values = (8, 6, 4, 2, 3, 5, 7, 9)
    result = _tune({n: _result(values[n - 1]) for n in range(1, 9)}, [{'avg_latency': 'min'}])
    assert result.selections[0].selected_value == 4


def test_typed_perf_results_do_not_supply_defaulted_missing_metrics() -> None:
    raw = _result(0.0, percentile=False)
    typed = {
        'metrics': BenchmarkSummary.from_dict(raw['metrics']),
        'percentiles': PercentileResult.from_transposed(raw['percentiles']),
    }
    assert 'p99_ttft' not in get_metric_values(typed)
    assert get_metric_values(typed)['avg_latency'] == 0.0


def test_each_constraint_group_has_a_machine_readable_selection() -> None:
    result = _tune(
        {n: _result(n * 0.01) for n in range(1, 5)},
        [{'avg_latency': '<=0.02s'}, {'avg_latency': '<=0.04s'}],
    )
    assert [selection.selected_value for selection in result.selections] == [2, 4]
    assert all(selection.status == 'best_observed' for selection in result.selections)
    assert len(result.probes) == 4


def test_missing_metric_does_not_invalidate_an_independent_group() -> None:
    result = _tune(
        {1: _result(0.01, percentile=False)},
        [{'p99_ttft': '<=50ms'}, {'avg_latency': '<=0.02s'}],
    )
    assert [selection.selected_value for selection in result.selections] == [None, 1]
    assert result.probes[0].group_passes == {'1': False, '2': True}


@pytest.mark.parametrize(
    'params',
    [[], [{}], [1], [{'tps': 'max', 'avg_latency': '<=1s'}], [{'tps': 'max'}, {'rps': '<=1'}]],
)
def test_empty_or_mixed_extremum_conditions_are_rejected(params) -> None:
    with pytest.raises(ValueError):
        parse_sla_params(params)


@pytest.mark.parametrize(
    'settings',
    [
        {'sla_num_runs': 0},
        {'sla_lower_bound': 9, 'sla_upper_bound': 8},
        {'sla_fixed_parallel': 0},
        {'sla_number_multiplier': 0},
        {'sla_number_multiplier': float('inf')},
    ],
)
def test_invalid_sla_settings_fail_before_running(settings) -> None:
    with pytest.raises(ValueError):
        Arguments(model='mock', sla_auto_tune=True, sla_params=[{'rps': '<=1'}], **settings)


def test_embedding_unsupported_metric_fails_before_runner() -> None:
    with TemporaryDirectory() as output_dir:
        args = Arguments(
            model='mock',
            api='embedding',
            outputs_dir=output_dir,
            sla_auto_tune=True,
            sla_params=[{'p99_ttft': '<=10ms'}],
        )
        with pytest.raises(ValueError, match='Metrics unavailable'):
            run_sla_auto_tune(args, lambda *_: pytest.fail('runner must not be called'))


def test_perf_entrypoint_preserves_pressure_keyed_result() -> None:
    with TemporaryDirectory() as output_dir:
        args = Arguments(
            model='mock',
            outputs_dir=output_dir,
            no_timestamp=True,
            sla_auto_tune=True,
            sla_params=[{'avg_latency': '<=0.02s'}],
            sla_lower_bound=1,
            sla_upper_bound=2,
            sla_num_runs=1,
        )

        def runner(run_args: Arguments, _output_path: str) -> dict:
            return {'run': _result(run_args.parallel * 0.01)}

        with patch('evalscope.perf.main.run_one_benchmark', side_effect=runner):
            result = run_perf_benchmark(args)
        assert isinstance(result, dict)
        assert result.selections[0].selected_value == 2
        with open(f'{output_dir}/mock/sla_summary.json', encoding='utf-8') as summary_file:
            assert json.load(summary_file) == dict(result)
        assert all(key.startswith('parallel_') for key in result)
        assert all('metrics' in value for value in result.values())
        restored = pickle.loads(pickle.dumps(result))
        assert restored == result
        assert restored.selections[0].selected_value == 2


def test_rate_search_keeps_fixed_parallel_and_request_multiplier() -> None:
    with TemporaryDirectory() as output_dir:
        args = Arguments(
            model='mock',
            outputs_dir=output_dir,
            sla_auto_tune=True,
            sla_variable='rate',
            sla_params=[{'avg_latency': '<=0.03s'}],
            rate=2,
            sla_lower_bound=1,
            sla_upper_bound=4,
            sla_fixed_parallel=7,
            sla_num_runs=1,
        )

        def runner(run_args: Arguments, _output_path: str) -> dict:
            assert run_args.parallel == 7
            assert run_args.number == 2 * run_args.rate
            return {'run': _result(run_args.rate * 0.01)}

        result = run_sla_auto_tune(args, runner)
        assert all(key.startswith('rate_') for key in result)
        assert result.selections[0].selected_value == 3


def test_sla_auto_tune_starts_local_server_and_visualizer() -> None:
    with TemporaryDirectory() as output_dir:
        args = Arguments(
            model='mock',
            api='local',
            outputs_dir=output_dir,
            no_timestamp=True,
            visualizer='swanlab',
            sla_auto_tune=True,
            sla_params=[{'avg_latency': '<=1s'}],
        )
        # ``threading`` is mocked so the server check does not depend on when a real thread runs.
        with patch('evalscope.perf.main.init_visualizer') as init_visualizer, \
                patch('evalscope.perf.main.threading') as threading, \
                patch('evalscope.perf.main.configure_logging'), \
                patch('evalscope.perf.main.run_sla_auto_tune') as tune:
            server_start = threading.Thread.return_value.start
            tune.side_effect = lambda *_: {'visualizer': init_visualizer.called, 'server': server_start.called}
            result = run_perf_benchmark(args)

        assert threading.Thread.call_args.kwargs['target'] is start_app
        assert result == {'visualizer': True, 'server': True}


def test_sla_auto_tune_rejects_unknown_metric_before_starting_server() -> None:
    with TemporaryDirectory() as output_dir:
        args = Arguments(
            model='mock',
            api='local',
            outputs_dir=output_dir,
            no_timestamp=True,
            sla_auto_tune=True,
            sla_params=[{'avg_latencyy': '<=1s'}],
        )
        with patch('evalscope.perf.main.threading') as threading, patch('evalscope.perf.main.configure_logging'):
            with pytest.raises(ValueError, match='Unknown SLA metric'):
                run_perf_benchmark(args)

        threading.Thread.assert_not_called()
