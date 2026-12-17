"""Reasoning-token reporting for reasoning models (issue #2260).

Semantics required by the issue discussion:

- A missing ``reasoning_tokens`` field means *unknown*, never zero.
- Aggregation only covers requests that actually reported the field; the
  request-coverage denominator is exposed so readers can tell how much of the
  run the averages describe.
- Reasoning tokens are already included in completion/output tokens and must
  not be added to total token counts a second time.
- Reports produced before the field existed must still load.
"""

import asyncio
import json
import sqlite3

import pytest

from evalscope.perf.arguments import Arguments
from evalscope.perf.plugin.api.anthropic_api import AnthropicMessagesPlugin
from evalscope.perf.plugin.api.default_api import DefaultApiPlugin
from evalscope.perf.plugin.api.openai_responses_api import OpenAIResponsesPlugin
from evalscope.perf.utils.benchmark_util import BenchmarkData, BenchmarkMetrics, MetricsAccumulator
from evalscope.perf.utils.db_util import (
    DatabaseColumns,
    create_result_table,
    get_percentile_results,
    insert_benchmark_data,
)
from evalscope.perf.utils.perf_constants import Metrics, PercentileMetrics
from evalscope.perf.utils.perf_models import BenchmarkSummary


class _DummyPlugin:
    def parse_responses(self, responses, request=None, **kwargs):
        return 10, 5


def _request(reasoning_tokens):
    """A finalized successful request; ``None`` means the server omitted the field."""
    data = BenchmarkData(request='')
    data.success = True
    data.start_time = 0.0
    data.completed_time = 1.0
    data.chunk_times = [0.5]
    data.prompt_tokens = 100
    data.completion_tokens = 50
    data.reasoning_tokens = reasoning_tokens
    return data


def _accumulate(*requests):
    acc = MetricsAccumulator()
    plugin = _DummyPlugin()
    for req in requests:
        acc.update(req, plugin)
    return acc


class TestAccumulation:
    def test_partial_coverage(self):
        result = _accumulate(_request(30), _request(None)).to_result()

        # Average only over the reporting sample (30/1), not force-zeroed to 30/100.
        assert result.avg_reasoning_tokens == pytest.approx(30.0)
        assert result.total_reasoning_tokens == 30
        assert result.reasoning_request_coverage_percent == pytest.approx(50.0)

    def test_full_coverage_and_zero_is_reported(self):
        result = _accumulate(_request(30), _request(0)).to_result()

        assert result.avg_reasoning_tokens == pytest.approx(15.0)
        assert result.total_reasoning_tokens == 30
        assert result.reasoning_request_coverage_percent == pytest.approx(100.0)

    def test_no_reported_field_is_not_applicable(self):
        result = _accumulate(_request(None), _request(None)).to_result()

        assert result.avg_reasoning_tokens == -1
        assert result.total_reasoning_tokens == 0
        assert result.reasoning_request_coverage_percent == -1

    def test_reasoning_not_double_counted_in_total_tokens(self):
        # completion_tokens=50 already includes the 30 reasoning tokens.
        result = _accumulate(_request(30)).to_result()

        assert result.avg_completion_tokens == pytest.approx(50.0)
        assert result.avg_total_token_throughput == pytest.approx(150.0)  # (100+50)/1s


class TestSummaryFields:
    def test_llm_summary_includes_reasoning_fields_when_reported(self):
        metrics = _accumulate(_request(30), _request(10)).to_result()
        message = metrics.create_message(api_type='openai')

        assert message[Metrics.TOTAL_REASONING_TOKENS] == 40
        assert message[Metrics.AVERAGE_REASONING_TOKENS_PER_REQUEST] == pytest.approx(20.0)
        assert message[Metrics.REASONING_REQUEST_COVERAGE_PERCENT] == pytest.approx(100.0)

    def test_llm_summary_omits_reasoning_fields_when_absent(self):
        metrics = _accumulate(_request(None)).to_result()
        message = metrics.create_message(api_type='openai')

        assert Metrics.TOTAL_REASONING_TOKENS not in message
        assert Metrics.AVERAGE_REASONING_TOKENS_PER_REQUEST not in message
        assert Metrics.REASONING_REQUEST_COVERAGE_PERCENT not in message


class TestSummaryPersistence:
    def test_benchmark_summary_persists_reasoning_metrics(self):
        """Regression: BenchmarkSummary must keep the three reasoning keys instead of
        silently dropping them (pydantic extra='ignore'), otherwise the summary JSON,
        HTML report and multi-run averaging never see them."""
        from evalscope.perf.utils.perf_models import BenchmarkSummary

        metrics = _accumulate(_request(30), _request(10)).to_result()
        message = metrics.create_message(api_type='openai')

        summary = BenchmarkSummary.from_dict(message)
        dumped = summary.to_dict()

        assert dumped[Metrics.TOTAL_REASONING_TOKENS] == 40
        assert dumped[Metrics.AVERAGE_REASONING_TOKENS_PER_REQUEST] == pytest.approx(20.0)
        assert dumped[Metrics.REASONING_REQUEST_COVERAGE_PERCENT] == pytest.approx(100.0)

    def test_benchmark_summary_omits_reasoning_metrics_when_absent(self):
        from evalscope.perf.utils.perf_models import BenchmarkSummary

        metrics = _accumulate(_request(None)).to_result()
        summary = BenchmarkSummary.from_dict(metrics.create_message(api_type='openai'))

        dumped = summary.to_dict()
        assert Metrics.TOTAL_REASONING_TOKENS not in dumped
        assert Metrics.AVERAGE_REASONING_TOKENS_PER_REQUEST not in dumped
        assert Metrics.REASONING_REQUEST_COVERAGE_PERCENT not in dumped

class TestMultiRunAveraging:
    def test_averaging_skips_metrics_missing_from_any_run(self):
        """Regression: a run whose provider never reported reasoning_tokens omits
        the keys entirely; averaging must skip them rather than bias the mean
        with zeros or resurrect the keys as 0."""
        from evalscope.perf.utils.db_util import average_results

        reported = BenchmarkSummary.from_dict(
            _accumulate(_request(30), _request(10)).to_result().create_message(api_type='openai')
        ).to_dict()
        silent = BenchmarkSummary.from_dict(
            _accumulate(_request(None)).to_result().create_message(api_type='openai')
        ).to_dict()
        assert Metrics.TOTAL_REASONING_TOKENS in reported
        assert Metrics.TOTAL_REASONING_TOKENS not in silent

        # First run reported, second didn't: keys must not be averaged as zero.
        avg = average_results([{'metrics': reported}, {'metrics': silent}])['metrics']
        assert Metrics.TOTAL_REASONING_TOKENS not in avg
        assert Metrics.AVERAGE_REASONING_TOKENS_PER_REQUEST not in avg
        assert Metrics.REASONING_REQUEST_COVERAGE_PERCENT not in avg
        # Unrelated metrics still average.
        assert avg[Metrics.TOTAL_REQUESTS] == 1.5  # (1 + 2) / 2 runs

        # First run silent: keys must not be resurrected from later runs.
        avg2 = average_results([{'metrics': silent}, {'metrics': reported}])['metrics']
        assert Metrics.TOTAL_REASONING_TOKENS not in avg2

    def test_averaged_result_validates_against_benchmark_summary(self):
        """Regression: averaging turns Total Reasoning Tokens into a fractional
        float; print_summary validates the averaged dict with
        BenchmarkSummary.from_dict, so the int field must round before
        validation (like concurrency/total_requests)."""
        from evalscope.perf.utils.db_util import average_results

        runs = []
        for total in (40, 35, 31):
            message = _accumulate(_request(total)).to_result().create_message(api_type='openai')
            runs.append({'metrics': BenchmarkSummary.from_dict(message).to_dict()})
        avg = average_results(runs)['metrics']
        assert avg[Metrics.TOTAL_REASONING_TOKENS] == pytest.approx(35.333, abs=0.01)

        # Must not raise ValidationError.
        summary = BenchmarkSummary.from_dict(avg)
        assert summary.total_reasoning_tokens == 35

class TestChatCompletionsCapture:
    """usage.completion_tokens_details.reasoning_tokens, driven through process_request."""

    URL = 'http://provider/v1/chat/completions'

    @staticmethod
    def _process(body: dict) -> BenchmarkData:
        plugin = DefaultApiPlugin(Arguments(model='test-model', api='openai', tokenizer_path=None))

        class _Response:

            def __init__(self, payload: dict) -> None:
                self.headers = {'Content-Type': 'application/json'}
                self.status = 200
                self._payload = payload

            async def __aenter__(self):
                return self

            async def __aexit__(self, *exc_info) -> None:
                return None

            async def json(self) -> dict:
                return self._payload

            async def text(self) -> str:
                return json.dumps(self._payload)

        class _Session:

            def __init__(self, payload: dict) -> None:
                self._payload = payload

            def post(self, *args, **kwargs) -> _Response:
                return _Response(self._payload)

        return asyncio.run(plugin.process_request(_Session(body), TestChatCompletionsCapture.URL, {}, {}))

    @staticmethod
    def _payload(reasoning):
        return {
            'choices': [{'message': {'role': 'assistant', 'content': 'ok'}, 'index': 0}],
            'usage': {
                'prompt_tokens': 10,
                'completion_tokens': 25,
                'completion_tokens_details': {
                    'reasoning_tokens': reasoning
                },
            },
        }

    def test_non_stream_captures_reasoning_tokens(self):
        output = self._process(self._payload(20))
        assert output.success is True
        assert output.reasoning_tokens == 20
        assert (output.prompt_tokens, output.completion_tokens) == (10, 25)

    def test_non_integer_reasoning_tokens_is_unreported(self):
        """A string must not reach the accumulator (it would raise TypeError on ``+=``)."""
        output = self._process(self._payload('7'))
        assert output.success is True
        assert output.reasoning_tokens is None
        # The rest of the usage block is still captured.
        assert output.completion_tokens == 25

    def test_explicit_zero_is_captured(self):
        output = self._process(self._payload(0))
        assert output.reasoning_tokens == 0

    def test_missing_details_means_unknown(self):
        payload = {
            'choices': [{'message': {'role': 'assistant', 'content': 'ok'}, 'index': 0}],
            'usage': {
                'prompt_tokens': 10,
                'completion_tokens': 25
            },
        }
        assert self._process(payload).reasoning_tokens is None

    def test_non_integer_prompt_tokens_is_unreported(self):
        """The same guard applies to every usage field, not just reasoning_tokens."""
        payload = {
            'choices': [{'message': {'role': 'assistant', 'content': 'ok'}, 'index': 0}],
            'usage': {
                'prompt_tokens': '10',
                'completion_tokens': 25
            },
        }
        output = self._process(payload)
        assert output.prompt_tokens is None
        assert output.completion_tokens == 25

class TestResponsesCapture:
    """usage.output_tokens_details.reasoning_tokens via _set_cached_tokens."""

    def test_output_tokens_details_captured(self):
        output = BenchmarkData(request={})
        usage = {'input_tokens': 10, 'output_tokens': 25, 'output_tokens_details': {'reasoning_tokens': 18}}
        OpenAIResponsesPlugin._set_cached_tokens(output, usage)
        assert output.reasoning_tokens == 18

    def test_missing_details_leaves_unknown(self):
        output = BenchmarkData(request={})
        OpenAIResponsesPlugin._set_cached_tokens(output, {'input_tokens': 10, 'output_tokens': 25})
        assert output.reasoning_tokens is None

    def test_explicit_zero_is_captured(self):
        output = BenchmarkData(request={})
        OpenAIResponsesPlugin._set_cached_tokens(output, {'output_tokens_details': {'reasoning_tokens': 0}})
        assert output.reasoning_tokens == 0


    def test_non_integer_reasoning_tokens_is_unreported(self):
        """Regression (Yunnglin review on #2263): a non-integer reasoning_tokens
        (e.g. the string '7') must be treated as unreported instead of raising
        TypeError in the metrics consumer; explicit zero stays a measured 0."""
        bogus = BenchmarkData(request={})
        OpenAIResponsesPlugin._set_cached_tokens(bogus, {'output_tokens_details': {'reasoning_tokens': '7'}})
        assert bogus.reasoning_tokens is None
        zero = BenchmarkData(request={})
        OpenAIResponsesPlugin._set_cached_tokens(zero, {'output_tokens_details': {'reasoning_tokens': 0}})
        assert zero.reasoning_tokens == 0
class TestResponsesUsageValidation:
    """A wrong-typed base count must not reach the accumulator (Yunnglin review)."""

    URL = 'http://provider/v1/responses'

    @staticmethod
    def _process(payload: dict) -> BenchmarkData:
        plugin = OpenAIResponsesPlugin(Arguments(model='test-model', api='openai_responses'))

        class _Response:

            def __init__(self, payload: dict) -> None:
                self.headers = {'Content-Type': 'application/json'}
                self.status = 200
                self._payload = payload

            async def __aenter__(self):
                return self

            async def __aexit__(self, *exc_info) -> None:
                return None

            async def json(self) -> dict:
                return self._payload

            async def text(self) -> str:
                return json.dumps(self._payload)

        class _Session:

            def __init__(self, payload: dict) -> None:
                self._payload = payload

            def post(self, *args, **kwargs) -> _Response:
                return _Response(self._payload)

        return asyncio.run(plugin.process_request(_Session(payload), TestResponsesUsageValidation.URL, {}, {}))

    @staticmethod
    def _payload(usage: dict) -> dict:
        return {'status': 'completed', 'output': [], 'usage': usage}

    def test_string_input_tokens_does_not_raise_in_accumulator(self):
        """HTTP 200 with ``usage={"input_tokens": "4", "output_tokens": 2}``."""
        output = self._process(self._payload({'input_tokens': '4', 'output_tokens': 2}))
        assert output.success is True
        # The malformed count is dropped; the valid one is still recorded.
        assert output.prompt_tokens == 0
        assert output.completion_tokens == 2
        accumulator = MetricsAccumulator()
        accumulator.update(output, OpenAIResponsesPlugin(Arguments(model='m', api='openai_responses')))
        assert accumulator.total_prompt_tokens == 0

    def test_string_output_tokens_does_not_raise_in_accumulator(self):
        """HTTP 200 with ``usage={"input_tokens": 4, "output_tokens": "2"}``."""
        output = self._process(self._payload({'input_tokens': 4, 'output_tokens': '2'}))
        assert output.success is True
        assert output.prompt_tokens == 4
        assert output.completion_tokens == 0
        accumulator = MetricsAccumulator()
        accumulator.update(output, OpenAIResponsesPlugin(Arguments(model='m', api='openai_responses')))
        assert accumulator.total_completion_tokens == 0

    def test_integer_counts_are_measured(self):
        """The 4/2 control: well-formed counts are recorded as measured values."""
        output = self._process(self._payload({'input_tokens': 4, 'output_tokens': 2}))
        assert output.success is True
        assert (output.prompt_tokens, output.completion_tokens) == (4, 2)

class TestAnthropicCapture:
    """The declared counts, driven through ``parse_responses``."""

    @staticmethod
    def _parse(usage: dict):
        return AnthropicMessagesPlugin(Arguments(model='test-model', api='anthropic')).parse_responses(
            [{'type': 'message', 'usage': usage}]
        )

    def test_well_formed_usage(self):
        assert self._parse({'input_tokens': 10, 'output_tokens': 25}) == (10, 25)

    @pytest.mark.parametrize('key', ['input_tokens', 'output_tokens'])
    def test_non_integer_count_is_a_failed_request(self, key):
        """A string count must be reported as an invalid response, not a ``TypeError``."""
        usage = {'input_tokens': 10, 'output_tokens': 25, key: '10'}
        with pytest.raises(ValueError, match='Missing or invalid Anthropic token usage'):
            self._parse(usage)

    def test_non_integer_cache_count_degrades_to_zero(self):
        """Cache fields are optional: a malformed one must not fail the request."""
        assert self._parse({
            'input_tokens': 10,
            'output_tokens': 25,
            'cache_read_input_tokens': '2',
            'cache_creation_input_tokens': None
        }) == (10, 25)

    def test_negative_cache_count_is_clamped(self):
        assert self._parse({'input_tokens': 10, 'output_tokens': 25, 'cache_read_input_tokens': -3}) == (10, 25)

class TestDatabaseRoundTrip:
    def test_insert_and_percentile_query(self, tmp_path):
        db_path = str(tmp_path / 'benchmark_data.db')
        with sqlite3.connect(db_path) as con:
            cursor = con.cursor()
            create_result_table(cursor)

            insert_benchmark_data(cursor, _request(30))
            insert_benchmark_data(cursor, _request(None))
            con.commit()

            # The reasoning metrics are summary-only; the result table must not
            # gain a column for them, so a pre-existing database keeps working.
            cursor.execute('PRAGMA table_info(result)')
            columns = {row[1] for row in cursor.fetchall()}
            assert 'reasoning_tokens' not in columns

        percentile = get_percentile_results(db_path, api_type='openai')
        flat = {}
        for row in percentile.rows:
            for key, value in row.to_dict().items():
                flat.setdefault(key, []).append(value)
        assert 'Reasoning tokens' not in flat

    def test_old_report_without_column_still_loads(self, tmp_path):
        """A database written before this change must still load."""
        db_path = str(tmp_path / 'old.db')
        with sqlite3.connect(db_path) as con:
            cursor = con.cursor()
            cursor.execute(
                """CREATE TABLE result(
                      request TEXT, start_time REAL, inter_token_latencies TEXT, success INTEGER,
                      response_messages TEXT, completed_time REAL, latency REAL, first_chunk_latency REAL,
                      prompt_tokens INTEGER, completion_tokens INTEGER, max_gpu_memory_cost REAL,
                      time_per_output_token REAL, request_id TEXT, is_stream INTEGER
                   )"""
            )
            cursor.execute(
                "INSERT INTO result(request, start_time, inter_token_latencies, success, response_messages,"
                " completed_time, latency, first_chunk_latency, prompt_tokens, completion_tokens,"
                " max_gpu_memory_cost, time_per_output_token, request_id, is_stream)"
                " VALUES ('', 0, '[]', 1, '', 1, 1.0, 0.2, 10, 5, 0, 0.01, NULL, 1)"
            )
            con.commit()

        percentile = get_percentile_results(db_path, api_type='openai')
        assert percentile is not None
