"""Unit tests for ``OpenaiPlugin.parse_responses``.

These cover the behavior of the usage-block parsing branch, including
the cases where an OpenAI-compatible endpoint returns a partial usage
block (e.g. Vertex AI's Gemini 2.5 reasoning mode omits
``completion_tokens`` from ``usage`` when ``max_tokens`` is reached
with only reasoning tokens emitted).
"""
import asyncio
import copy
import json
import unittest

import pytest
from aiohttp import ClientSession, web
from aiohttp.test_utils import TestServer

from evalscope.perf.arguments import Arguments
from evalscope.perf.plugin.api.openai_api import OpenaiPlugin
from evalscope.perf.utils.benchmark_util import MetricsAccumulator


@pytest.fixture
def plugin():
    """Return an ``OpenaiPlugin`` instance with no tokenizer configured.

    Using ``tokenizer_path=None`` lets us assert that the usage-block
    branch returns directly when ``prompt_tokens`` or
    ``completion_tokens`` is present, without falling through to the
    content-based tokenization path (which would raise ``ValueError``
    because no tokenizer is available).
    """
    args = Arguments(model='test-model', api='openai', number=1, parallel=1)
    return OpenaiPlugin(args)


def test_parse_responses_full_usage(plugin):
    """Standard case: both prompt_tokens and completion_tokens present."""
    responses = [{'usage': {'prompt_tokens': 100, 'completion_tokens': 50}}]
    assert plugin.parse_responses(responses) == (100, 50)


def test_parse_responses_missing_completion_tokens(plugin):
    """Vertex Gemini 2.5 reasoning-mode shape: completion_tokens omitted.

    Derives completion_tokens from ``total_tokens - prompt_tokens`` instead of
    collapsing it to 0 or raising ``KeyError``.
    """
    responses = [{
        'choices': [{
            'finish_reason': 'length',
            'index': 0
        }],
        'usage': {
            'prompt_tokens': 7180,
            'total_tokens': 7193,
            'completion_tokens_details': {
                'reasoning_tokens': 13
            },
        },
    }]
    assert plugin.parse_responses(responses) == (7180, 13)


def test_parse_responses_missing_completion_tokens_uses_reasoning_tokens(plugin):
    """When both ``completion_tokens`` and ``total_tokens`` are absent, use ``reasoning_tokens``."""
    responses = [{
        'choices': [{
            'finish_reason': 'length',
            'index': 0
        }],
        'usage': {
            'prompt_tokens': 7180,
            'completion_tokens_details': {
                'reasoning_tokens': 13
            },
        },
    }]
    assert plugin.parse_responses(responses) == (7180, 13)


def test_parse_responses_missing_prompt_tokens_derives_from_total_tokens(plugin):
    """When ``prompt_tokens`` is omitted, derive it from ``total_tokens - completion_tokens``."""
    responses = [{'usage': {'completion_tokens': 25, 'total_tokens': 100}}]
    assert plugin.parse_responses(responses) == (75, 25)


def test_parse_responses_missing_prompt_tokens(plugin):
    """Symmetric case: only ``completion_tokens`` is present."""
    responses = [{'usage': {'completion_tokens': 25}}]
    assert plugin.parse_responses(responses) == (0, 25)


def test_parse_responses_null_completion_tokens(plugin):
    """``completion_tokens: null`` is treated the same as missing."""
    responses = [{'usage': {'prompt_tokens': 42, 'completion_tokens': None}}]
    assert plugin.parse_responses(responses) == (42, 0)


def test_parse_responses_explicit_zero_tokens(plugin):
    """Explicit ``0`` values are returned, not treated as missing.

    Falling through to content-based tokenization here would raise
    ``ValueError`` when no tokenizer is configured. The
    ``'prompt_tokens' in usage or 'completion_tokens' in usage`` check
    guarantees we honor explicit zeros and avoid the fall-through.
    """
    responses = [{'usage': {'prompt_tokens': 0, 'completion_tokens': 0}}]
    assert plugin.parse_responses(responses) == (0, 0)


def test_parse_responses_empty_response_list(plugin):
    """An empty response list returns ``(0, 0)`` (unchanged behavior)."""
    assert plugin.parse_responses([]) == (0, 0)


def test_parse_responses_stream_last_chunk_usage(plugin):
    """Streaming case: only the final chunk carries the usage block."""
    responses = [
        {
            'choices': [{
                'delta': {
                    'content': 'hello'
                }
            }]
        },
        {
            'choices': [{
                'delta': {
                    'content': ' world'
                }
            }]
        },
        {
            'choices': [{
                'finish_reason': 'stop'
            }],
            'usage': {
                'prompt_tokens': 8,
                'completion_tokens': 2
            },
        },
    ]
    assert plugin.parse_responses(responses) == (8, 2)


def test_parse_responses_usage_present_but_empty_falls_through(plugin):
    """An empty usage block (``{}``) should fall through to content parsing.

    With no tokenizer configured and no parseable content, the
    content-based path raises ``ValueError`` — verifying that the
    usage-branch did NOT swallow this case and return ``(0, 0)`` (which
    would mask a missing-tokenizer misconfiguration).
    """
    responses = [{'usage': {}}]
    with pytest.raises(ValueError):
        plugin.parse_responses(responses, request='{}')


class _StubTokenizer:
    """Minimal tokenizer stand-in: ``encode`` returns one token per character.

    Lets the content-based branch of ``parse_responses`` run end-to-end
    (``__calculate_tokens_from_content`` → ``_count_output_tokens``) without
    loading a real HF tokenizer, so we can assert on null-content handling.
    """

    def encode(self, text, add_special_tokens=False):
        return list(text)


@pytest.fixture
def plugin_with_tokenizer():
    """``OpenaiPlugin`` with a stub tokenizer so the content-based path runs.

    The default ``plugin`` fixture uses ``tokenizer_path=None``; when a
    response lacks a usage block that makes ``parse_responses`` raise
    ``ValueError`` before ever reaching the ``delta_contents`` join. To
    exercise the join (the site of the null-content crash), inject a
    trivial tokenizer whose ``encode`` returns one token per character.
    """
    args = Arguments(model='test-model', api='openai', number=1, parallel=1)
    plug = OpenaiPlugin(args)
    plug.tokenizer = _StubTokenizer()
    return plug


def test_parse_responses_non_stream_tool_call_null_content(plugin_with_tokenizer):
    """Non-stream tool-call: ``message.content`` is ``None`` (tool_calls set).

    Before the fix, ``delta_contents[0] = [None]`` and ``''.join`` raised
    ``TypeError: sequence item 0: expected str instance, NoneType found``.
    The fill site now coerces ``None`` to ``''``, so the content-based
    path yields 0 output tokens instead of crashing.
    """
    responses = [{
        'object': 'chat.completion',
        'choices': [{
            'index': 0,
            'message': {
                'content': None,
                'tool_calls': [{
                    'id': 'call_1',
                    'type': 'function',
                    'function': {
                        'name': 'get_weather',
                        'arguments': '{}',
                    },
                }],
            },
            'finish_reason': 'tool_calls',
        }],
    }]
    assert plugin_with_tokenizer.parse_responses(responses, request='{}') == (0, 0)


def test_parse_responses_stream_tool_call_null_delta_content(plugin_with_tokenizer):
    """Streaming tool-call: some chunks carry ``delta.content: None``.

    Before the fix, ``delta_contents[0].append(None)`` made ``''.join``
    raise ``TypeError`` as soon as any chunk in the stream had a null
    ``content`` field (common when the chunk only carries ``tool_calls``).
    The fill site now coerces ``None`` to ``''``.
    """
    responses = [
        {
            'object': 'chat.completion.chunk',
            'choices': [{'index': 0, 'delta': {'role': 'assistant'}}],
        },
        {
            'object': 'chat.completion.chunk',
            'choices': [{
                'index': 0,
                'delta': {
                    'content': None,
                    'tool_calls': [{
                        'id': 'call_1',
                        'type': 'function',
                        'function': {
                            'name': 'get_weather',
                            'arguments': '{}',
                        },
                    }],
                },
            }],
        },
        {
            'object': 'chat.completion.chunk',
            'choices': [{'index': 0, 'delta': {}, 'finish_reason': 'tool_calls'}],
        },
    ]
    assert plugin_with_tokenizer.parse_responses(responses, request='{}') == (0, 0)


def test_parse_responses_stream_counts_reasoning_tokens(plugin_with_tokenizer):
    """Without usage, the fallback counts reasoning text like the answer.

    Reasoning deltas already count as output for TTFT/ITL, so leaving them out
    of ``completion_tokens`` inflated TPOT.
    """
    responses = [
        {'object': 'chat.completion.chunk', 'choices': [{'index': 0, 'delta': {'role': 'assistant'}}]},
        {'object': 'chat.completion.chunk', 'choices': [{'index': 0, 'delta': {'reasoning_content': 'think'}}]},
        {'object': 'chat.completion.chunk', 'choices': [{'index': 0, 'delta': {'reasoning': 'ing'}}]},
        {'object': 'chat.completion.chunk', 'choices': [{'index': 0, 'delta': {'content': 'ok'}}]},
    ]
    # One token per character: 'think' + 'ing' + 'ok'.
    assert plugin_with_tokenizer.parse_responses(responses, request='{}') == (0, 10)


def test_parse_responses_non_stream_counts_reasoning_tokens(plugin_with_tokenizer):
    responses = [{
        'object': 'chat.completion',
        'choices': [{
            'index': 0,
            'message': {'content': 'ok', 'reasoning_content': 'thinking'},
            'finish_reason': 'stop',
        }],
    }]
    assert plugin_with_tokenizer.parse_responses(responses, request='{}') == (0, 10)


def test_parse_responses_partial_usage_falls_back_to_tokenizer_for_missing_completion(plugin_with_tokenizer):
    """Partial usage with only ``prompt_tokens`` keeps prompt count and counts streamed content via tokenizer."""
    responses = [
        {'object': 'chat.completion.chunk', 'choices': [{'index': 0, 'delta': {'reasoning_content': 'thinking'}}]},
        {'object': 'chat.completion.chunk', 'choices': [{'index': 0, 'delta': {}, 'finish_reason': 'length'}]},
        {'object': 'chat.completion.chunk', 'choices': [], 'usage': {'prompt_tokens': 7180}},
    ]
    assert plugin_with_tokenizer.parse_responses(responses, request='{}') == (7180, 8)


def test_parse_responses_reasoning_tokens_does_not_shadow_visible_content(plugin_with_tokenizer):
    """When visible content is present and ``total_tokens`` is absent, count full content instead of reasoning subset."""
    responses = [
        {'object': 'chat.completion.chunk', 'choices': [{'index': 0, 'delta': {'reasoning_content': 'think'}}]},
        {'object': 'chat.completion.chunk', 'choices': [{'index': 0, 'delta': {'content': 'answer'}}]},
        {
            'object': 'chat.completion.chunk',
            'choices': [],
            'usage': {
                'prompt_tokens': 7180,
                'completion_tokens_details': {'reasoning_tokens': 13},
            },
        },
    ]
    # 'think' (5) + 'answer' (6) = 11 tokens from content, not 13 from reasoning_tokens alone.
    assert plugin_with_tokenizer.parse_responses(responses, request='{}') == (7180, 11)


def test_parse_responses_partial_usage_preserves_completion_when_tokenizer_input_fails():
    """A failing tokenizer chat-template fallback must not discard already-parsed ``completion_tokens``."""

    class _NoChatTemplateTokenizer:
        chat_template = None

        def apply_chat_template(self, *args, **kwargs):
            raise ValueError('Cannot use chat template functions because tokenizer.chat_template is not set.')

        def encode(self, text, add_special_tokens=False):
            return list(text)

    args = Arguments(model='test-model', api='openai', number=1, parallel=1)
    plug = OpenaiPlugin(args)
    plug.tokenizer = _NoChatTemplateTokenizer()
    request = '{"messages": [{"role": "user", "content": "hi"}]}'
    responses = [{'usage': {'completion_tokens': 25}}]
    assert plug.parse_responses(responses, request=request) == (0, 25)


def test_parse_responses_partial_usage_without_tokenizer_logs_warning(plugin):
    """Defaulting an unrecoverable missing count to 0 emits a warning."""
    responses = [{'usage': {'prompt_tokens': 7180}}]
    with unittest.TestCase().assertLogs('evalscope', level='WARNING') as cm:
        assert plugin.parse_responses(responses) == (7180, 0)
    assert any('completion_tokens' in msg for msg in cm.output)


class _MergeSensitiveTokenizer:
    """Tokenizer that merges 'AB' into a single token, exposing accidental candidate splicing or per-chunk encoding."""

    def __init__(self):
        self.calls: list[str] = []

    def apply_chat_template(self, *args, **kwargs):
        return [11, 12]

    def encode(self, text: str, add_special_tokens: bool = False):
        self.calls.append(text)
        tokens = []
        i = 0
        while i < len(text):
            if text[i : i + 2] == 'AB':
                tokens.append('AB')
                i += 2
            else:
                tokens.append(text[i])
                i += 1
        return tokens


@pytest.mark.parametrize(
    'responses',
    [
        pytest.param(
            [{'object': 'chat.completion', 'choices': [{'index': 0, 'message': {'content': 'ABC'}}]}],
            id='non_stream_indexed',
        ),
        pytest.param(
            [{'object': 'chat.completion', 'choices': [{'message': {'content': 'ABC'}}]}],
            id='non_stream_unindexed',
        ),
        pytest.param(
            [
                {'object': 'chat.completion.chunk', 'choices': [{'index': 0, 'delta': {'role': 'assistant'}}]},
                {'object': 'chat.completion.chunk', 'choices': [{'index': 0, 'delta': {'content': 'A'}}]},
                {'object': 'chat.completion.chunk', 'choices': [{'index': 0, 'delta': {'content': 'BC'}}]},
                {'object': 'chat.completion.chunk', 'choices': [{'index': 0, 'delta': {}, 'finish_reason': 'stop'}]},
            ],
            id='stream_indexed',
        ),
        pytest.param(
            [
                {'object': 'chat.completion.chunk', 'choices': [{'delta': {'role': 'assistant'}}]},
                {'object': 'chat.completion.chunk', 'choices': [{'delta': {'content': 'A'}}]},
                {'object': 'chat.completion.chunk', 'choices': [{'delta': {'content': 'BC'}}]},
                {'object': 'chat.completion.chunk', 'choices': [{'delta': {}, 'finish_reason': 'stop'}]},
            ],
            id='stream_unindexed',
        ),
        pytest.param(
            [
                {'choices': [{'delta': {'content': 'A'}}]},
                {'choices': [{'delta': {'content': 'BC'}}]},
                {'choices': [{'finish_reason': 'stop'}]},
            ],
            id='no_object_delta_unindexed',
        ),
        pytest.param(
            [{'choices': [{'message': {'content': 'ABC'}}]}],
            id='no_object_message_unindexed',
        ),
        pytest.param(
            [{'object': 'text_completion', 'choices': [{'text': 'ABC'}]}],
            id='text_completion_unindexed',
        ),
    ],
)
def test_parse_responses_single_choice_indexed_and_unindexed_match(responses):
    """Single-choice responses produce the same token count with or without `index`, encoding full joined text."""
    tok = _MergeSensitiveTokenizer()
    plug = OpenaiPlugin(Arguments(model='test-model', api='openai'), tokenizer=tok)

    # 'A' + 'BC' joined -> 'ABC' -> ['AB', 'C'] (2 tokens), whereas per-chunk encoding would give 3.
    assert plug.parse_responses(responses, request='{}') == (0, 2)
    assert tok.calls == ['ABC']


def test_parse_responses_unindexed_stream_counts_reasoning_and_content(plugin_with_tokenizer):
    """Unindexed streaming chunks count both reasoning and visible content."""
    responses = [
        {'object': 'chat.completion.chunk', 'choices': [{'delta': {'role': 'assistant'}}]},
        {'object': 'chat.completion.chunk', 'choices': [{'delta': {'reasoning_content': 'think'}}]},
        {'object': 'chat.completion.chunk', 'choices': [{'delta': {'content': 'ok'}}]},
        {'object': 'chat.completion.chunk', 'choices': [{'delta': {}, 'finish_reason': 'stop'}]},
    ]
    assert plugin_with_tokenizer.parse_responses(responses, request='{}') == (0, 7)


def test_parse_responses_unindexed_without_tokenizer_still_raises(plugin):
    """Without usage or a tokenizer, unindexed responses still raise ValueError."""
    responses = [{'object': 'chat.completion', 'choices': [{'message': {'content': 'ABC'}}]}]
    with pytest.raises(ValueError, match='Unable to retrieve usage information'):
        plugin.parse_responses(responses, request='{}')


@pytest.mark.parametrize(
    'responses,expected',
    [
        pytest.param(
            [
                {'object': 'chat.completion.chunk', 'choices': [{'delta': {'content': 'ABC'}}]},
                {
                    'object': 'chat.completion.chunk',
                    'choices': [],
                    'usage': {'prompt_tokens': 10, 'completion_tokens': 99},
                },
            ],
            (10, 99),
            id='full_usage_overrides_tokenizer',
        ),
        pytest.param(
            [
                {'object': 'chat.completion.chunk', 'choices': [{'delta': {'content': 'ABC'}}]},
                {'object': 'chat.completion.chunk', 'choices': [], 'usage': {'prompt_tokens': 10}},
            ],
            (10, 3),
            id='partial_usage_stream_unindexed_fallback',
        ),
        pytest.param(
            [
                {
                    'object': 'chat.completion',
                    'choices': [{'message': {'content': 'ABC'}}],
                    'usage': {'prompt_tokens': 10, 'completion_tokens': None},
                }
            ],
            (10, 3),
            id='partial_usage_non_stream_unindexed_null_completion_fallback',
        ),
        pytest.param(
            [
                {
                    'object': 'chat.completion',
                    'choices': [{'message': {'content': 'ABC'}}],
                    'usage': {'prompt_tokens': 10, 'total_tokens': 17},
                }
            ],
            (10, 7),
            id='partial_usage_total_tokens_derivation_preserved',
        ),
    ],
)
def test_parse_responses_unindexed_usage_precedence_and_partial_fallback(plugin_with_tokenizer, responses, expected):
    """Server usage remains authoritative; partial usage falls back to tokenizer for unindexed choices."""
    assert plugin_with_tokenizer.parse_responses(responses, request='{}') == expected


@pytest.mark.parametrize(
    'responses',
    [
        pytest.param(
            [
                {
                    'object': 'chat.completion',
                    'choices': [
                        {'index': 0, 'message': {'content': 'A'}},
                        {'index': 1, 'message': {'content': 'B'}},
                    ],
                }
            ],
            id='non_stream_indexed_0_1',
        ),
        pytest.param(
            [
                {
                    'object': 'chat.completion',
                    'choices': [
                        {'index': 1, 'message': {'content': 'B'}},
                        {'index': 0, 'message': {'content': 'A'}},
                    ],
                }
            ],
            id='non_stream_indexed_1_0',
        ),
        pytest.param(
            [
                {
                    'object': 'chat.completion',
                    'choices': [
                        {'message': {'content': 'A'}},
                        {'index': 0, 'message': {'content': 'B'}},
                    ],
                }
            ],
            id='non_stream_unindexed_and_explicit_zero',
        ),
        pytest.param(
            [
                {
                    'object': 'chat.completion',
                    'choices': [
                        {'message': {'content': 'A'}},
                        {'message': {'content': 'B'}},
                    ],
                }
            ],
            id='non_stream_two_unindexed',
        ),
        pytest.param(
            [
                {
                    'object': 'chat.completion.chunk',
                    'choices': [
                        {'delta': {'content': 'A'}},
                        {'index': 0, 'delta': {'content': 'B'}},
                    ],
                }
            ],
            id='stream_unindexed_and_explicit_zero',
        ),
        pytest.param(
            [
                {
                    'object': 'chat.completion.chunk',
                    'choices': [
                        {'delta': {'content': 'A'}},
                        {'delta': {'content': 'B'}},
                    ],
                }
            ],
            id='stream_two_unindexed',
        ),
    ],
)
def test_parse_responses_multi_choice_not_overwritten_or_spliced(responses):
    """Distinct candidates must neither overwrite each other nor be spliced before tokenization."""
    tok = _MergeSensitiveTokenizer()
    plug = OpenaiPlugin(Arguments(model='test-model', api='openai'), tokenizer=tok)

    # Separate encoding: 'A' (1) + 'B' (1) = 2 tokens. Splicing 'AB' or overwriting would yield 1.
    assert plug.parse_responses(responses, request='{}') == (0, 2)


def test_unindexed_chat_choices_end_to_end_metrics_pipeline():
    """End-to-end HTTP -> BenchmarkData.finalize -> MetricsAccumulator pipeline for unindexed choices."""

    class _LocalTokenizer:
        def apply_chat_template(self, *args, **kwargs):
            return [11, 12]

        def encode(self, text: str, add_special_tokens: bool = False):
            return list(text.encode())

    async def _run():
        plug = OpenaiPlugin(Arguments(model='offline', api='openai'), tokenizer=_LocalTokenizer())

        async def handle(req: web.Request):
            body = await req.json()
            stream = body['stream']
            mode = req.match_info['mode']
            if stream:
                chunks = [
                    {'object': 'chat.completion.chunk', 'choices': [{'delta': {'role': 'assistant'}}]},
                    {'object': 'chat.completion.chunk', 'choices': [{'delta': {'content': 'A'}}]},
                    {
                        'object': 'chat.completion.chunk',
                        'choices': [{'delta': {'content': 'BC'}, 'finish_reason': 'stop'}],
                    },
                ]
                if mode == 'indexed':
                    for chunk in chunks:
                        chunk['choices'][0]['index'] = 0
                if mode == 'usage':
                    chunks.append(
                        {
                            'object': 'chat.completion.chunk',
                            'choices': [],
                            'usage': {'prompt_tokens': 2, 'completion_tokens': 3},
                        }
                    )
                sse = ''.join(f'data: {json.dumps(chunk)}\n\n' for chunk in chunks) + 'data: [DONE]\n\n'
                return web.Response(text=sse, content_type='text/event-stream')

            choice = {'message': {'role': 'assistant', 'content': 'ABC'}, 'finish_reason': 'stop'}
            if mode == 'indexed':
                choice['index'] = 0
            payload = {'object': 'chat.completion', 'choices': [choice]}
            if mode == 'usage':
                payload['usage'] = {'prompt_tokens': 2, 'completion_tokens': 3}
            return web.json_response(payload)

        app = web.Application()
        app.router.add_post('/{mode}', handle)
        async with TestServer(app, host='127.0.0.1') as server, ClientSession() as session:
            for stream in (True, False):
                for mode in ('indexed', 'unindexed', 'usage'):
                    req_body = plug.build_request({'messages': [{'role': 'user', 'content': 'Hi'}], 'stream': stream})
                    data = await plug.process_request(session, str(server.make_url(f'/{mode}')), {}, req_body)
                    raw_snapshot = copy.deepcopy(data.response_messages)

                    acc = MetricsAccumulator(concurrency=1)
                    acc.update(data, plug)
                    result = acc.to_result()

                    assert data.success is True
                    assert data.generated_text == 'ABC'
                    assert data.prompt_tokens == 2
                    assert data.completion_tokens == 3
                    assert acc.total_completion_tokens == 3
                    assert result.avg_completion_tokens == 3
                    assert result.avg_output_token_throughput > 0
                    assert data.response_messages == raw_snapshot

    asyncio.run(_run())
