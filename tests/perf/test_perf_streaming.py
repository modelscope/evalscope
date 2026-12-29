# Copyright (c) Alibaba, Inc. and its affiliates.
"""Streaming performance benchmark tests.

Covers SSE streaming against both the OpenAI-compatible chat/completions
endpoint and the local model backend.
"""
import json
import sqlite3
import unittest
from contextlib import closing
from typing import AsyncIterator
from unittest.mock import MagicMock, patch

from evalscope.perf.arguments import Arguments
from evalscope.perf.main import run_perf_benchmark
from evalscope.perf.plugin.api.default_api import StreamedResponseHandler
from evalscope.perf.plugin.api.openai_api import OpenaiPlugin
from evalscope.perf.plugin.api.openai_responses_api import OpenAIResponsesPlugin, _extract_sse_data
from evalscope.perf.utils.benchmark_util import MetricsAccumulator
from evalscope.perf.utils.db_util import create_result_table, insert_benchmark_data
from tests.perf.perf_test_base import LOCAL_CHAT_URL, PerfTestBase


class TestStreamedResponseHandler(unittest.TestCase):
    """Unit tests for SSE chunk parsing, covering multi-field SSE blocks
    (id:/event:/data:) and stream endings without a trailing separator."""

    def test_extracts_data_from_sse_event_with_metadata(self) -> None:
        handler = StreamedResponseHandler()

        messages = handler.add_chunk(b'id: chunk-1\nevent: message\ndata: {"choices": []}\n\n')

        self.assertEqual(messages, ['data: {"choices": []}'])
        self.assertEqual(json.loads(messages[0].removeprefix('data:').strip()), {'choices': []})

    def test_ignores_sse_metadata_without_data(self) -> None:
        handler = StreamedResponseHandler()

        messages = handler.add_chunk(b'event: ping\nid: keepalive\n\n')

        self.assertEqual(messages, [])

    def test_merges_multiple_data_lines_without_losing_content(self) -> None:
        handler = StreamedResponseHandler()

        messages = handler.add_chunk(b'event: message\ndata: {"a": 1,\ndata: "b": 2}\n\n')

        self.assertEqual(len(messages), 1)
        # The reconstructed message keeps a single leading 'data:' prefix, so
        # downstream per-line extractors (e.g. _extract_sse_data) must not
        # silently drop the continuation content.
        self.assertEqual(_extract_sse_data(messages[0]), messages[0].removeprefix('data:').strip())
        self.assertEqual(json.loads(messages[0].removeprefix('data:').strip()), {'a': 1, 'b': 2})

    def test_flushes_leftover_buffer_starting_with_metadata_without_trailing_separator(self) -> None:
        """A stream that ends right after the JSON payload (no trailing
        '\\n\\n') must still be parsed, even if the leftover buffer starts
        with SSE metadata fields (id:/event:) instead of 'data:'."""
        handler = StreamedResponseHandler()

        messages = handler.add_chunk(b'id: chunk-2\nevent: message\ndata: {"choices": []}')

        self.assertEqual(messages, ['data: {"choices": []}'])
        self.assertEqual(handler.buffer, '')

    def test_flushes_leftover_done_starting_with_metadata(self) -> None:
        handler = StreamedResponseHandler()

        messages = handler.add_chunk(b'event: done\ndata: [DONE]')

        self.assertEqual(messages, ['data: [DONE]'])
        self.assertEqual(handler.buffer, '')

    def test_waits_for_incomplete_json_buffer(self) -> None:
        handler = StreamedResponseHandler()

        self.assertEqual(handler.add_chunk(b'data: {"choices":'), [])
        self.assertEqual(handler.add_chunk(b' []}'), ['data: {"choices": []}'])

    def test_preserves_unicode_line_separators_in_json_payload(self) -> None:
        for separator in ('\x85', '\u2028', '\u2029'):
            expected = {'choices': [{'text': f'before{separator}after'}]}
            payload = json.dumps(expected, ensure_ascii=False)
            event = f'data: {payload}\n\n'.encode()

            for split_at in range(len(event) + 1):
                with self.subTest(separator=repr(separator), split_at=split_at):
                    handler = StreamedResponseHandler()
                    messages = handler.add_chunk(event[:split_at])
                    messages.extend(handler.add_chunk(event[split_at:]))

                    self.assertEqual(messages, [f'data: {payload}'])
                    self.assertEqual(json.loads(messages[0].removeprefix('data:').strip()), expected)
                    self.assertEqual(_extract_sse_data(messages[0]), payload)


class TestDefaultApiPluginMetrics(unittest.IsolatedAsyncioTestCase):

    async def test_metadata_only_chunks_do_not_affect_output_timings(self) -> None:
        events = [
            {'object': 'chat.completion.chunk', 'choices': [{'delta': {'role': 'assistant', 'content': ''}}]},
            {'object': 'chat.completion.chunk', 'choices': [{'delta': {'content': 'H'}}]},
            {'object': 'chat.completion.chunk', 'choices': [{'delta': {'content': 'i'}}]},
            {
                'object': 'chat.completion.chunk',
                'choices': [{'delta': {}, 'finish_reason': 'stop'}],
                'usage': {'prompt_tokens': 3, 'completion_tokens': 2},
            },
        ]
        stream = ''.join(f'data: {json.dumps(event)}\n\n' for event in events) + 'data: [DONE]\n\n'

        async def iter_chunks() -> AsyncIterator[bytes]:
            yield stream.encode()

        response = MagicMock()
        response.status = 200
        response.headers = {'Content-Type': 'text/event-stream'}
        response.content.iter_any.return_value = iter_chunks()
        response.__aenter__.return_value = response
        client_session = MagicMock()
        client_session.post.return_value = response

        plugin = OpenaiPlugin(Arguments(model='test-model'))
        timestamps = [0.0, 0.1, 0.45, 0.65, 0.9]
        with patch('evalscope.perf.plugin.api.default_api.time.perf_counter', side_effect=timestamps):
            output = await plugin.process_request(client_session, 'http://localhost/v1/chat/completions', {}, {})

        self.assertAlmostEqual(output.first_chunk_latency, 0.45)
        self.assertEqual(len(output.inter_chunk_latency), 1)
        self.assertAlmostEqual(output.inter_chunk_latency[0], 0.2)
        self.assertEqual(output.generated_text, 'Hi')
        self.assertAlmostEqual(output.query_latency, 0.9)
        self.assertEqual(output.response_messages, events)
        self.assertEqual((output.prompt_tokens, output.completion_tokens), (3, 2))

    async def test_reasoning_alias_contributes_to_output_timings(self) -> None:
        events = [
            {'object': 'chat.completion.chunk', 'choices': [{'delta': {'role': 'assistant'}}]},
            {
                'object': 'chat.completion.chunk',
                'choices': [{'delta': {'reasoning_content': '', 'reasoning': 'think'}}],
            },
            {'object': 'chat.completion.chunk', 'choices': [{'delta': {'reasoning': 'ing'}}]},
            {
                'object': 'chat.completion.chunk',
                'choices': [{'delta': {}, 'finish_reason': 'length'}],
                'usage': {'prompt_tokens': 3, 'completion_tokens': 2},
            },
        ]
        stream = ''.join(f'data: {json.dumps(event)}\n\n' for event in events) + 'data: [DONE]\n\n'

        async def iter_chunks() -> AsyncIterator[bytes]:
            yield stream.encode()

        response = MagicMock()
        response.status = 200
        response.headers = {'Content-Type': 'text/event-stream'}
        response.content.iter_any.return_value = iter_chunks()
        response.__aenter__.return_value = response
        client_session = MagicMock()
        client_session.post.return_value = response

        plugin = OpenaiPlugin(Arguments(model='test-model'))
        timestamps = [0.0, 0.1, 0.45, 0.65, 0.9]
        with patch('evalscope.perf.plugin.api.default_api.time.perf_counter', side_effect=timestamps):
            output = await plugin.process_request(client_session, 'http://localhost/v1/chat/completions', {}, {})

        self.assertAlmostEqual(output.first_chunk_latency, 0.45)
        self.assertEqual(len(output.inter_chunk_latency), 1)
        self.assertAlmostEqual(output.inter_chunk_latency[0], 0.2)
        self.assertEqual(output.generated_text, 'thinking')

    async def test_structured_reasoning_contributes_to_output_timings(self) -> None:
        events = [
            {'object': 'chat.completion.chunk', 'choices': [{'delta': {'role': 'assistant'}}]},
            {
                'object': 'chat.completion.chunk',
                'choices': [{'delta': {'reasoning_details': [{'type': 'reasoning.text'}]}}],
            },
            {
                'object': 'chat.completion.chunk',
                'choices': [{'delta': {'reasoning_details': [{'type': 'reasoning.text', 'text': 'think'}]}}],
            },
            {
                'object': 'chat.completion.chunk',
                'choices': [{'delta': {'reasoning_details': [{'type': 'reasoning.encrypted', 'data': 'opaque'}]}}],
            },
            {
                'object': 'chat.completion.chunk',
                'choices': [{'delta': {'reasoning_details': [{'type': 'reasoning.summary', 'summary': 'brief'}]}}],
            },
            {
                'object': 'chat.completion.chunk',
                'choices': [{'delta': {}, 'finish_reason': 'length'}],
                'usage': {'prompt_tokens': 3, 'completion_tokens': 2},
            },
        ]
        stream = ''.join(f'data: {json.dumps(event)}\n\n' for event in events) + 'data: [DONE]\n\n'

        async def iter_chunks() -> AsyncIterator[bytes]:
            yield stream.encode()

        response = MagicMock()
        response.status = 200
        response.headers = {'Content-Type': 'text/event-stream'}
        response.content.iter_any.return_value = iter_chunks()
        response.__aenter__.return_value = response
        client_session = MagicMock()
        client_session.post.return_value = response

        plugin = OpenaiPlugin(Arguments(model='test-model'))
        timestamps = [0.0, 0.1, 0.2, 0.45, 0.65, 0.8, 0.9]
        with patch('evalscope.perf.plugin.api.default_api.time.perf_counter', side_effect=timestamps):
            output = await plugin.process_request(client_session, 'http://localhost/v1/chat/completions', {}, {})

        self.assertAlmostEqual(output.first_chunk_latency, 0.45)
        self.assertEqual(len(output.inter_chunk_latency), 1)
        self.assertAlmostEqual(output.inter_chunk_latency[0], 0.35)
        self.assertEqual(output.generated_text, '')

    async def test_empty_deltas_count_as_decode_steps(self) -> None:
        # One token per chunk, no speculation; two steps decode to an empty delta.
        events = [
            {'object': 'chat.completion.chunk', 'choices': [{'delta': {'role': 'assistant', 'content': ''}}]},
            {'object': 'chat.completion.chunk', 'choices': [{'delta': {'content': '重要'}}]},
            {'object': 'chat.completion.chunk', 'choices': [{'delta': {'content': ''}}]},
            {'object': 'chat.completion.chunk', 'choices': [{'delta': {'content': '的'}}]},
            {
                'object': 'chat.completion.chunk',
                'choices': [{'delta': {'content': ''}, 'finish_reason': 'stop'}],
                'usage': {'prompt_tokens': 3, 'completion_tokens': 4},
            },
        ]
        stream = ''.join(f'data: {json.dumps(event, ensure_ascii=False)}\n\n' for event in events) + 'data: [DONE]\n\n'

        async def iter_chunks() -> AsyncIterator[bytes]:
            yield stream.encode()

        response = MagicMock()
        response.status = 200
        response.headers = {'Content-Type': 'text/event-stream'}
        response.content.iter_any.return_value = iter_chunks()
        response.__aenter__.return_value = response
        client_session = MagicMock()
        client_session.post.return_value = response

        plugin = OpenaiPlugin(Arguments(model='test-model'))
        timestamps = [0.0, 0.1, 0.45, 0.65, 0.85, 1.05]
        with patch('evalscope.perf.plugin.api.default_api.time.perf_counter', side_effect=timestamps):
            output = await plugin.process_request(client_session, 'http://localhost/v1/chat/completions', {}, {})
        output.finalize(plugin)

        self.assertEqual(len(output.inter_chunk_latency), 1)
        self.assertAlmostEqual(output.inter_chunk_latency[0], 0.4)
        self.assertAlmostEqual(output.decoded_tokens_per_iter, 1.0)

    async def test_tool_calls_contribute_to_output_timings(self) -> None:
        call_start = {'index': 0, 'id': 'call_1', 'type': 'function', 'function': {'name': 'get_weather'}}
        events = [
            {'object': 'chat.completion.chunk', 'choices': [{'delta': {'role': 'assistant'}}]},
            {'object': 'chat.completion.chunk', 'choices': [{'delta': {'tool_calls': [call_start]}}]},
            {
                'object': 'chat.completion.chunk',
                'choices': [{'delta': {'tool_calls': [{'index': 0, 'function': {'arguments': '{"city": "Paris"}'}}]}}],
            },
            {
                'object': 'chat.completion.chunk',
                'choices': [{'delta': {}, 'finish_reason': 'tool_calls'}],
                'usage': {'prompt_tokens': 3, 'completion_tokens': 2},
            },
        ]
        stream = ''.join(f'data: {json.dumps(event)}\n\n' for event in events) + 'data: [DONE]\n\n'

        async def iter_chunks() -> AsyncIterator[bytes]:
            yield stream.encode()

        response = MagicMock()
        response.status = 200
        response.headers = {'Content-Type': 'text/event-stream'}
        response.content.iter_any.return_value = iter_chunks()
        response.__aenter__.return_value = response
        client_session = MagicMock()
        client_session.post.return_value = response

        plugin = OpenaiPlugin(Arguments(model='test-model'))
        timestamps = [0.0, 0.1, 0.45, 0.65, 0.9]
        with patch('evalscope.perf.plugin.api.default_api.time.perf_counter', side_effect=timestamps):
            output = await plugin.process_request(client_session, 'http://localhost/v1/chat/completions', {}, {})

        self.assertAlmostEqual(output.first_chunk_latency, 0.45)
        self.assertEqual(len(output.inter_chunk_latency), 1)
        self.assertAlmostEqual(output.inter_chunk_latency[0], 0.2)
        self.assertEqual(output.generated_text, '')

    async def test_non_json_terminator_is_skipped(self) -> None:
        events = [
            {'object': 'chat.completion.chunk', 'choices': [{'delta': {'content': 'H'}}]},
            {'object': 'chat.completion.chunk', 'choices': [{'delta': {'content': 'i'}}]},
        ]
        stream = ''.join(f'data: {json.dumps(event)}\n\n' for event in events) + 'data: [END]\n\n'

        async def iter_chunks() -> AsyncIterator[bytes]:
            yield stream.encode()

        response = MagicMock()
        response.status = 200
        response.headers = {'Content-Type': 'text/event-stream'}
        response.content.iter_any.return_value = iter_chunks()
        response.__aenter__.return_value = response
        client_session = MagicMock()
        client_session.post.return_value = response

        plugin = OpenaiPlugin(Arguments(model='test-model'))
        timestamps = [0.0, 0.2, 0.5]
        with patch('evalscope.perf.plugin.api.default_api.time.perf_counter', side_effect=timestamps):
            output = await plugin.process_request(client_session, 'http://localhost/v1/chat/completions', {}, {})

        self.assertTrue(output.success)
        self.assertEqual(output.generated_text, 'Hi')
        self.assertEqual(output.response_messages, events)
        self.assertAlmostEqual(output.first_chunk_latency, 0.2)
        self.assertAlmostEqual(output.query_latency, 0.5)

    async def test_usage_only_final_chunk_is_retained_in_response_messages(self) -> None:
        events = [
            {'object': 'chat.completion.chunk', 'choices': [{'delta': {'content': 'H'}}]},
            {'object': 'chat.completion.chunk', 'choices': [{'delta': {'content': 'i'}, 'finish_reason': 'stop'}]},
            {
                'object': 'chat.completion.chunk',
                'choices': [],
                'usage': {
                    'prompt_tokens': 10,
                    'completion_tokens': 2,
                    'prompt_tokens_details': {'cached_tokens': 4},
                },
            },
        ]
        stream = ''.join(f'data: {json.dumps(event)}\n\n' for event in events) + 'data: [DONE]\n\n'

        async def iter_chunks() -> AsyncIterator[bytes]:
            yield stream.encode()

        response = MagicMock()
        response.status = 200
        response.headers = {'Content-Type': 'text/event-stream'}
        response.content.iter_any.return_value = iter_chunks()
        response.__aenter__.return_value = response
        client_session = MagicMock()
        client_session.post.return_value = response

        plugin = OpenaiPlugin(Arguments(model='test-model'))
        timestamps = [0.0, 0.2, 0.5, 0.6]
        with patch('evalscope.perf.plugin.api.default_api.time.perf_counter', side_effect=timestamps):
            output = await plugin.process_request(client_session, 'http://localhost/v1/chat/completions', {}, {})

        self.assertTrue(output.success)
        self.assertEqual(output.generated_text, 'Hi')
        self.assertEqual(output.response_messages, events)
        self.assertEqual((output.prompt_tokens, output.completion_tokens), (10, 2))
        self.assertEqual(output.real_cached_tokens, 4)
        self.assertEqual(output.n_decode_chunks, 2)

    async def test_usage_only_final_chunk_with_partial_usage_finalizes_cleanly(self) -> None:
        events = [
            {'object': 'chat.completion.chunk', 'choices': [{'index': 0, 'delta': {'reasoning_content': 'thinking'}}]},
            {'object': 'chat.completion.chunk', 'choices': [{'index': 0, 'delta': {}, 'finish_reason': 'length'}]},
            {
                'object': 'chat.completion.chunk',
                'choices': [],
                'usage': {
                    'prompt_tokens': 7180,
                    'total_tokens': 7193,
                    'completion_tokens_details': {'reasoning_tokens': 13},
                },
            },
        ]
        stream = ''.join(f'data: {json.dumps(event)}\n\n' for event in events) + 'data: [DONE]\n\n'

        async def iter_chunks() -> AsyncIterator[bytes]:
            yield stream.encode()

        response = MagicMock()
        response.status = 200
        response.headers = {'Content-Type': 'text/event-stream'}
        response.content.iter_any.return_value = iter_chunks()
        response.__aenter__.return_value = response
        client_session = MagicMock()
        client_session.post.return_value = response

        plugin = OpenaiPlugin(Arguments(model='gemini-2.5-pro', api='openai'))
        timestamps = [0.0, 0.2, 0.4, 0.5]
        with patch('evalscope.perf.plugin.api.default_api.time.perf_counter', side_effect=timestamps):
            output = await plugin.process_request(client_session, 'http://localhost/v1/chat/completions', {}, {})

        self.assertTrue(output.success)
        self.assertEqual(output.response_messages, events)
        self.assertEqual(output.prompt_tokens, 7180)
        self.assertIsNone(output.completion_tokens)
        output.finalize(plugin)
        self.assertEqual((output.prompt_tokens, output.completion_tokens), (7180, 13))
        self.assertAlmostEqual(output.time_per_output_token, (0.5 - 0.2) / (13 - 1))
        self.assertGreater(output.decoded_tokens_per_iter, 0)

    async def test_usage_only_final_chunk_partial_usage_falls_back_to_tokenizer(self) -> None:
        events = [
            {'object': 'chat.completion.chunk', 'choices': [{'index': 0, 'delta': {'reasoning_content': 'thinking'}}]},
            {'object': 'chat.completion.chunk', 'choices': [{'index': 0, 'delta': {}, 'finish_reason': 'length'}]},
            {
                'object': 'chat.completion.chunk',
                'choices': [],
                'usage': {'prompt_tokens': 7180},
            },
        ]
        stream = ''.join(f'data: {json.dumps(event)}\n\n' for event in events) + 'data: [DONE]\n\n'

        async def iter_chunks() -> AsyncIterator[bytes]:
            yield stream.encode()

        response = MagicMock()
        response.status = 200
        response.headers = {'Content-Type': 'text/event-stream'}
        response.content.iter_any.return_value = iter_chunks()
        response.__aenter__.return_value = response
        client_session = MagicMock()
        client_session.post.return_value = response

        class _CharTokenizer:
            def encode(self, text: str, add_special_tokens: bool = False):
                return list(text)

        plugin = OpenaiPlugin(Arguments(model='gemini-2.5-pro', api='openai'))
        plugin.tokenizer = _CharTokenizer()
        timestamps = [0.0, 0.2, 0.4, 0.5]
        with patch('evalscope.perf.plugin.api.default_api.time.perf_counter', side_effect=timestamps):
            output = await plugin.process_request(client_session, 'http://localhost/v1/chat/completions', {}, {})

        self.assertTrue(output.success)
        self.assertEqual(output.response_messages, events)
        output.finalize(plugin)
        self.assertEqual((output.prompt_tokens, output.completion_tokens), (7180, 8))
        self.assertAlmostEqual(output.time_per_output_token, (0.5 - 0.2) / (8 - 1))
        self.assertGreater(output.decoded_tokens_per_iter, 0)

    async def test_usage_only_final_chunk_partial_usage_without_tokenizer_warns(self) -> None:
        events = [
            {'object': 'chat.completion.chunk', 'choices': [{'index': 0, 'delta': {'reasoning_content': 'thinking'}}]},
            {'object': 'chat.completion.chunk', 'choices': [{'index': 0, 'delta': {}, 'finish_reason': 'length'}]},
            {
                'object': 'chat.completion.chunk',
                'choices': [],
                'usage': {'prompt_tokens': 7180},
            },
        ]
        stream = ''.join(f'data: {json.dumps(event)}\n\n' for event in events) + 'data: [DONE]\n\n'

        async def iter_chunks() -> AsyncIterator[bytes]:
            yield stream.encode()

        response = MagicMock()
        response.status = 200
        response.headers = {'Content-Type': 'text/event-stream'}
        response.content.iter_any.return_value = iter_chunks()
        response.__aenter__.return_value = response
        client_session = MagicMock()
        client_session.post.return_value = response

        plugin = OpenaiPlugin(Arguments(model='gemini-2.5-pro', api='openai'))
        timestamps = [0.0, 0.2, 0.4, 0.5]
        with patch('evalscope.perf.plugin.api.default_api.time.perf_counter', side_effect=timestamps):
            output = await plugin.process_request(client_session, 'http://localhost/v1/chat/completions', {}, {})

        self.assertTrue(output.success)
        self.assertEqual(output.response_messages, events)
        with self.assertLogs('evalscope', level='WARNING') as cm:
            output.finalize(plugin)
        self.assertEqual((output.prompt_tokens, output.completion_tokens), (7180, 0))
        self.assertTrue(any('completion_tokens' in msg for msg in cm.output))

    async def test_n_choices_history_and_timings(self) -> None:
        """With n > 1 the history must only hold candidate 0, while any candidate's
        output starts the TTFT clock, regardless of the order inside one SSE event."""
        usage_event = {
            'object': 'chat.completion.chunk',
            'choices': [{'index': 0, 'delta': {}, 'finish_reason': 'stop'}],
            'usage': {'prompt_tokens': 3, 'completion_tokens': 2},
        }
        cases = {
            'zero_before_one': (
                [
                    {'object': 'chat.completion.chunk', 'choices': [{'index': 0, 'delta': {'role': 'assistant'}}]},
                    {
                        'object': 'chat.completion.chunk',
                        'choices': [
                            {'index': 0, 'delta': {}},
                            {'index': 1, 'delta': {'content': 'B'}},
                        ],
                    },
                    {'object': 'chat.completion.chunk', 'choices': [{'index': 0, 'delta': {'content': 'A'}}]},
                    usage_event,
                ],
                [0.0, 0.035, 0.04, 0.225, 0.4],
                0.04,
            ),
            'one_before_zero': (
                [
                    {'object': 'chat.completion.chunk', 'choices': [{'index': 0, 'delta': {'role': 'assistant'}}]},
                    {
                        'object': 'chat.completion.chunk',
                        'choices': [
                            {'index': 1, 'delta': {'content': 'B'}},
                            {'index': 0, 'delta': {}},
                        ],
                    },
                    {'object': 'chat.completion.chunk', 'choices': [{'index': 0, 'delta': {'content': 'A'}}]},
                    usage_event,
                ],
                [0.0, 0.035, 0.04, 0.225, 0.4],
                0.04,
            ),
            'separate_events': (
                [
                    {'object': 'chat.completion.chunk', 'choices': [{'index': 0, 'delta': {'role': 'assistant'}}]},
                    {'object': 'chat.completion.chunk', 'choices': [{'index': 1, 'delta': {'content': 'B'}}]},
                    {'object': 'chat.completion.chunk', 'choices': [{'index': 0, 'delta': {'content': 'A'}}]},
                    usage_event,
                ],
                [0.0, 0.035, 0.04, 0.225, 0.4],
                0.04,
            ),
        }

        for name, (events, timestamps, expected_ttft) in cases.items():
            with self.subTest(name=name):
                stream = ''.join(f'data: {json.dumps(event)}\n\n' for event in events) + 'data: [DONE]\n\n'

                async def iter_chunks() -> AsyncIterator[bytes]:
                    yield stream.encode()

                response = MagicMock()
                response.status = 200
                response.headers = {'Content-Type': 'text/event-stream'}
                response.content.iter_any.return_value = iter_chunks()
                response.__aenter__.return_value = response
                client_session = MagicMock()
                client_session.post.return_value = response

                plugin = OpenaiPlugin(Arguments(model='test-model'))
                with patch(
                    'evalscope.perf.plugin.api.default_api.time.perf_counter', side_effect=timestamps
                ):
                    output = await plugin.process_request(client_session, 'http://localhost/v1/chat/completions', {}, {})

                self.assertAlmostEqual(output.first_chunk_latency, expected_ttft)
                self.assertEqual(output.generated_text, 'A')
                self.assertEqual(output.response_messages, events)
                self.assertEqual((output.prompt_tokens, output.completion_tokens), (3, 2))
                self.assertTrue(output.success)

    async def test_n_choices_non_stream_history_uses_candidate_zero(self) -> None:
        payload = {
            'object': 'chat.completion',
            'choices': [
                {'index': 1, 'message': {'role': 'assistant', 'content': 'B'}},
                {'index': 0, 'message': {'role': 'assistant', 'content': 'A'}},
            ],
            'usage': {'prompt_tokens': 3, 'completion_tokens': 2},
        }
        response = MagicMock()
        response.status = 200
        response.headers = {'Content-Type': 'application/json'}
        response.__aenter__.return_value = response
        client_session = MagicMock()
        client_session.post.return_value = response

        async def json_result():
            return payload

        response.json = json_result

        plugin = OpenaiPlugin(Arguments(model='test-model'))
        output = await plugin.process_request(client_session, 'http://localhost/v1/chat/completions', {}, {})

        self.assertEqual(output.generated_text, 'A')
        self.assertEqual(output.response_messages, [payload])
        self.assertTrue(output.success)

    async def _run_stream(self, events: list[dict], timestamps: list[float]):
        stream = ''.join(f'data: {json.dumps(event)}\n\n' for event in events) + 'data: [DONE]\n\n'

        async def iter_chunks() -> AsyncIterator[bytes]:
            yield stream.encode()

        response = MagicMock()
        response.status = 200
        response.headers = {'Content-Type': 'text/event-stream'}
        response.content.iter_any.return_value = iter_chunks()
        response.__aenter__.return_value = response
        client_session = MagicMock()
        client_session.post.return_value = response

        plugin = OpenaiPlugin(Arguments(model='test-model'))
        with patch('evalscope.perf.plugin.api.default_api.time.perf_counter', side_effect=timestamps):
            return await plugin.process_request(client_session, 'http://localhost/v1/chat/completions', {}, {})

    async def _run_non_stream(self, payload: dict):
        async def json_result():
            return payload

        response = MagicMock()
        response.status = 200
        response.headers = {'Content-Type': 'application/json'}
        response.json = json_result
        response.__aenter__.return_value = response
        client_session = MagicMock()
        client_session.post.return_value = response

        plugin = OpenaiPlugin(Arguments(model='test-model'))
        return await plugin.process_request(client_session, 'http://localhost/v1/chat/completions', {}, {})

    async def test_malformed_choice_entries_fail_request(self) -> None:
        """`{\"choices\": [null]}` must fail in both the streaming and non-stream paths."""
        payload = {
            'choices': [None],
            'usage': {'prompt_tokens': 9, 'completion_tokens': 4, 'total_tokens': 13},
        }

        stream_output = await self._run_stream([payload], [0.0, 0.1])
        json_output = await self._run_non_stream(payload)

        for output in (stream_output, json_output):
            self.assertFalse(output.success)
            self.assertIn('Malformed choices', output.error or '')
            self.assertEqual(output.generated_text, '')

    async def test_usage_only_event_with_empty_choices_still_succeeds(self) -> None:
        events = [{'choices': [], 'usage': {'prompt_tokens': 7, 'completion_tokens': 2}}]
        output = await self._run_stream(events, [0.0, 0.1])

        self.assertTrue(output.success)
        self.assertEqual(output.generated_text, '')
        self.assertEqual((output.prompt_tokens, output.completion_tokens), (7, 2))

    async def test_invalid_usage_counts_fail_only_the_affected_request(self) -> None:
        plugin = OpenaiPlugin(Arguments(model='test-model'))
        valid = {'prompt_tokens': 7, 'completion_tokens': 2}
        for usage in (
            {**valid, 'prompt_tokens': -1},
            {**valid, 'completion_tokens': '2'},
            {**valid, 'completion_tokens': True},
            {**valid, 'completion_tokens': 1.5},
            {**valid, 'prompt_tokens': 2**63},
            [],
        ):
            with self.subTest(usage=usage):
                stream = await self._run_stream(
                    [{'choices': [{'delta': {'content': 'hi'}}]}, {'choices': [], 'usage': usage}],
                    [1.0, 1.1, 1.2],
                )
                non_stream = await self._run_non_stream({'choices': [{'message': {'content': 'hi'}}], 'usage': usage})
                accumulator = MetricsAccumulator()
                for output in (stream, non_stream):
                    self.assertFalse(output.success)
                    self.assertIn('usage', output.error or '')
                    accumulator.update(output, plugin)
                good = await self._run_non_stream({'choices': [{'message': {'content': 'ok'}}], 'usage': valid})
                accumulator.update(good, plugin)
                self.assertEqual((accumulator.n_failed, accumulator.n_success), (2, 1))
                self.assertEqual((accumulator.total_prompt_tokens, accumulator.total_completion_tokens), (7, 2))

    async def test_invalid_cached_tokens_preserve_chat_counts(self) -> None:
        plugin = OpenaiPlugin(Arguments(model='test-model'))
        for cached in ('4', True, -1, 1.5, 2**63):
            with self.subTest(cached=cached):
                usage = {'prompt_tokens': 7, 'completion_tokens': 2, 'prompt_tokens_details': {'cached_tokens': cached}}
                stream = await self._run_stream([{'choices': [], 'usage': usage}], [1.0, 1.1])
                non_stream = await self._run_non_stream({'usage': usage})
                for output in (stream, non_stream):
                    self.assertTrue(output.success, output.error)
                    output.finalize(plugin)
                    self.assertEqual((output.prompt_tokens, output.completion_tokens), (7, 2))
                    self.assertIsNone(output.real_cached_tokens)
                    self.assertIsNone(output.cached_tokens)

    async def test_mixed_chat_usage_reaches_metrics_and_sqlite(self) -> None:
        plugin = OpenaiPlugin(Arguments(model='test-model'))
        counts = {'prompt_tokens': 7, 'completion_tokens': 2}
        cases = [
            {'usage': {**counts, 'prompt_tokens_details': {'cached_tokens': '4'}}},
            {},
            {'usage': {}},
            {'usage': None},
            {'usage': {'prompt_tokens': None, 'completion_tokens': None}},
            {'usage': {**counts, 'completion_tokens': 2**63}},
            {'usage': {'prompt_tokens': 3, 'completion_tokens': 0, 'prompt_tokens_details': {'cached_tokens': 0}}},
        ]
        for stream in (False, True):
            with self.subTest(stream=stream), closing(sqlite3.connect(':memory:')) as db:
                cursor = db.cursor()
                create_result_table(cursor)
                accumulator = MetricsAccumulator()
                for case in cases:
                    choice = {'index': 0, 'delta' if stream else 'message': {'content': 'hi'}}
                    payload = {'choices': [choice], **case}
                    if stream:
                        output = await self._run_stream([payload], [1.0, 1.1])
                    else:
                        output = await self._run_non_stream(payload)
                    accumulator.update(output, plugin)
                    insert_benchmark_data(cursor, output)

                self.assertEqual((accumulator.n_success, accumulator.n_failed), (2, 5))
                self.assertEqual((accumulator.total_prompt_tokens, accumulator.total_completion_tokens), (10, 2))
                self.assertEqual((accumulator.n_cache_turns, accumulator.total_prompt_tokens_for_cache), (1, 3))
                rows = cursor.execute(
                    'SELECT success, prompt_tokens, completion_tokens, cached_tokens FROM result ORDER BY rowid'
                ).fetchall()
                self.assertEqual(rows, [(1, 7, 2, None)] + [(0, None, None, None)] * 5 + [(1, 3, 0, 0)])

    async def test_trailing_stop_chunk_does_not_hide_partial_usage(self) -> None:
        plugin = OpenaiPlugin(Arguments(model='test-model'))
        events = [
            {'choices': [{'index': 0, 'delta': {'content': 'hi'}}], 'usage': {'prompt_tokens': 7, 'total_tokens': 9}},
            {'choices': [{'index': 0, 'delta': {}, 'finish_reason': 'stop'}], 'usage': None},
        ]
        output = await self._run_stream(events, [1.0, 1.1, 1.2])
        output.finalize(plugin)
        self.assertTrue(output.success, output.error)
        self.assertEqual((output.prompt_tokens, output.completion_tokens), (7, 2))

    async def test_partial_usage_ignores_an_oversized_total_before_deriving_counts(self) -> None:
        plugin = OpenaiPlugin(Arguments(model='test-model'))
        usage = {
            'prompt_tokens': 7,
            'completion_tokens': None,
            'total_tokens': 2**64,
            'completion_tokens_details': {'reasoning_tokens': 3},
        }
        output = await self._run_stream([{'choices': [], 'usage': usage}], [1.0, 1.1])
        self.assertTrue(output.success)
        output.finalize(plugin)
        self.assertEqual((output.prompt_tokens, output.completion_tokens), (7, 3))

    async def test_unindexed_and_duplicate_candidates_are_not_concatenated(self) -> None:
        cases = {
            'two_unindexed': (
                [{'object': 'chat.completion.chunk', 'choices': [
                    {'delta': {'content': 'A'}},
                    {'delta': {'content': 'B'}},
                ]}],
                'A',
            ),
            'explicit_zero_beats_unindexed_sibling': (
                [{'object': 'chat.completion.chunk', 'choices': [
                    {'delta': {'content': 'B'}},
                    {'index': 0, 'delta': {'content': 'A'}},
                ]}],
                'A',
            ),
            'duplicate_explicit_zero': (
                [{'object': 'chat.completion.chunk', 'choices': [
                    {'index': 0, 'delta': {'content': 'A'}},
                    {'index': 0, 'delta': {'content': 'B'}},
                ]}],
                'A',
            ),
            'single_unindexed': (
                [{'object': 'chat.completion.chunk', 'choices': [{'delta': {'content': 'A'}}]}],
                'A',
            ),
        }
        for name, (events, expected) in cases.items():
            with self.subTest(name=name):
                output = await self._run_stream(events, [0.0, 0.1])
                self.assertEqual(output.generated_text, expected)
                self.assertTrue(output.success)

    async def test_unindexed_non_stream_prefers_explicit_candidate_zero(self) -> None:
        payload = {
            'object': 'chat.completion',
            'choices': [
                {'message': {'role': 'assistant', 'content': 'B'}},
                {'index': 0, 'message': {'role': 'assistant', 'content': 'A'}},
            ],
        }
        output = await self._run_non_stream(payload)

        self.assertEqual(output.generated_text, 'A')
        self.assertTrue(output.success)

    async def test_only_index_one_contributes_timing_not_history(self) -> None:
        events = [
            {'object': 'chat.completion.chunk', 'choices': [{'index': 1, 'delta': {'content': 'B'}}]},
            {'object': 'chat.completion.chunk', 'choices': [{'index': 1, 'delta': {'content': 'C'}}]},
        ]
        output = await self._run_stream(events, [0.0, 0.1, 0.25])

        self.assertEqual(output.generated_text, '')
        self.assertAlmostEqual(output.first_chunk_latency, 0.1)
        self.assertEqual(len(output.inter_chunk_latency), 1)
        self.assertAlmostEqual(output.inter_chunk_latency[0], 0.15)


class TestOpenAIResponsesPluginStreaming(unittest.IsolatedAsyncioTestCase):
    """Streaming tests for the OpenAI Responses API plugin."""

    async def test_control_events_do_not_shorten_output_intervals(self) -> None:
        events = [
            {'type': 'response.created', 'response': {'id': 'resp_test'}},
            {'type': 'response.reasoning_summary_text.delta', 'delta': 'Think'},
            {'type': 'response.reasoning_summary_text.done', 'text': 'Think'},
            {'type': 'response.output_item.added', 'item': {'type': 'message'}},
            {'type': 'response.output_text.delta', 'delta': 'Answer'},
            {'type': 'response.output_text.delta', 'delta': ''},
            {'type': 'response.output_text.delta', 'delta': '.'},
            {'type': 'response.completed', 'response': {'usage': {'input_tokens': 5, 'output_tokens': 3}}},
        ]
        stream = ''.join(f'data: {json.dumps(event)}\n\n' for event in events)

        async def iter_chunks() -> AsyncIterator[bytes]:
            yield stream.encode()

        response = MagicMock()
        response.status = 200
        response.headers = {'Content-Type': 'text/event-stream'}
        response.content.iter_any.return_value = iter_chunks()
        response.__aenter__.return_value = response
        client_session = MagicMock()
        client_session.post.return_value = response

        plugin = OpenAIResponsesPlugin(Arguments(model='test-model', api='openai_responses'))
        timestamps = [0.0, 0.1, 0.2, 0.3, 0.45, 0.6, 0.7, 0.9, 1.0]
        with patch('evalscope.perf.plugin.api.openai_responses_api.time.perf_counter', side_effect=timestamps):
            output = await plugin.process_request(client_session, 'http://localhost/v1/responses', {}, {})

        self.assertTrue(output.success)
        self.assertAlmostEqual(output.first_chunk_latency, 0.2)
        self.assertEqual(len(output.inter_chunk_latency), 2)
        self.assertAlmostEqual(output.inter_chunk_latency[0], 0.4)
        self.assertAlmostEqual(output.inter_chunk_latency[1], 0.3)
        self.assertAlmostEqual(output.query_latency, 1.0)
        self.assertEqual(output.generated_text, 'ThinkAnswer.')
        self.assertEqual((output.prompt_tokens, output.completion_tokens), (5, 3))
        self.assertEqual(output.response_messages, events)

    async def test_non_json_terminator_is_skipped(self) -> None:
        events = [
            {'type': 'response.output_text.delta', 'delta': 'Hello '},
            {'type': 'response.output_text.delta', 'delta': 'world'},
            {'type': 'response.completed', 'response': {'usage': {'input_tokens': 5, 'output_tokens': 2}}},
        ]
        stream = ''.join(f'data: {json.dumps(event)}\n\n' for event in events) + 'data: [END]\n\n'

        async def iter_chunks() -> AsyncIterator[bytes]:
            yield stream.encode()

        response = MagicMock()
        response.status = 200
        response.headers = {'Content-Type': 'text/event-stream'}
        response.content.iter_any.return_value = iter_chunks()
        response.__aenter__.return_value = response
        client_session = MagicMock()
        client_session.post.return_value = response

        plugin = OpenAIResponsesPlugin(Arguments(model='test-model', api='openai_responses'))
        timestamps = [0.0, 0.1, 0.2, 0.3]
        with patch('evalscope.perf.plugin.api.openai_responses_api.time.perf_counter', side_effect=timestamps):
            output = await plugin.process_request(client_session, 'http://localhost/v1/responses', {}, {})

        self.assertTrue(output.success)
        self.assertEqual(output.generated_text, 'Hello world')
        self.assertEqual((output.prompt_tokens, output.completion_tokens), (5, 2))
        self.assertEqual(len(output.response_messages), len(events))


class TestPerfStreaming(PerfTestBase):
    """Streaming (SSE) performance benchmarks."""

    def test_stream_openai_chat(self):
        """OpenAI chat/completions streaming benchmark.

        Sends 15 streaming requests at parallelism 1 using the openqa
        dataset against a local OpenAI-compatible chat/completions endpoint.
        Verifies that the SSE stream is correctly consumed and metrics are
        collected.
        """
        task_cfg = Arguments(
            url=LOCAL_CHAT_URL,
            parallel=1,
            model='Qwen2.5-0.5B-Instruct',
            number=15,
            api='openai',
            dataset='openqa',
            stream=True,
            debug=True,
        )
        run_perf_benchmark(task_cfg)

    def test_stream_local_chat(self):
        """Local model streaming benchmark.

        Launches a local model via the ``local`` API backend with streaming
        enabled and runs 5 requests with the openqa dataset.  Verifies that
        the local inference engine streams tokens correctly.
        """
        task_cfg = Arguments(
            parallel=1,
            model='Qwen/Qwen2.5-0.5B-Instruct',
            number=5,
            api='local',
            dataset='openqa',
            stream=True,
            debug=True,
        )
        run_perf_benchmark(task_cfg)


if __name__ == '__main__':
    unittest.main(buffer=False)
