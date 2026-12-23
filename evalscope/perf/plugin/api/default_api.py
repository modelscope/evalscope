import codecs
import json
import sys
import time
import traceback
from typing import Any, Dict

import aiohttp

from evalscope.perf.arguments import Arguments
from evalscope.perf.plugin.api.base import ApiPluginBase
from evalscope.perf.utils.benchmark_util import BenchmarkData, is_stream_body
from evalscope.utils.logger import get_logger

logger = get_logger()


def _parse_chat_delta(delta: Any) -> tuple[str, bool]:
    """Return concatenable text and whether a chat delta carries observable output."""
    if not isinstance(delta, dict):
        return '', False

    content_value = delta.get('content')
    content = content_value if isinstance(content_value, str) else ''

    reasoning_value = delta.get('reasoning_content')
    if not isinstance(reasoning_value, str) or not reasoning_value:
        reasoning_value = delta.get('reasoning')
    reasoning = reasoning_value if isinstance(reasoning_value, str) else ''

    text = content + reasoning
    if text:
        return text, True

    # Structured reasoning must only affect timing: providers disagree on whether
    # these values are incremental or cumulative, so appending them would corrupt
    # generated_text. Encrypted payloads and type-only records are metadata.
    # Tool calls are output as well; like structured reasoning they only affect
    # timing, since their argument fragments are not text the model returned.
    tool_calls = delta.get('tool_calls')
    if isinstance(tool_calls, list):
        for call in tool_calls:
            function = call.get('function') if isinstance(call, dict) else None
            if isinstance(function, dict) and any(
                isinstance(function.get(key), str) and function[key] for key in ('name', 'arguments')
            ):
                return '', True

    reasoning_details = delta.get('reasoning_details')
    if isinstance(reasoning_details, list):
        for detail in reasoning_details:
            if not isinstance(detail, dict):
                continue
            if any(isinstance(detail.get(key), str) and detail[key] for key in ('text', 'summary')):
                return '', True

    return '', False


def _choices_are_malformed(choices: Any) -> bool:
    """Return True when a truthy ``choices`` value is not a list of objects.

    Malformed entries must fail the request instead of being silently skipped:
    otherwise a broken server response would be counted as a successful request
    with an empty assistant message, and multi-turn runs would send the next turn
    with that empty history.
    """
    if not isinstance(choices, list):
        return True
    return any(not isinstance(choice, dict) for choice in choices)


def _malformed_choices_error(choices: Any) -> str:
    """Build the in-band error message for a malformed ``choices`` value."""
    detail = json.dumps(choices, ensure_ascii=False)
    return f'Malformed choices in response: {detail[:200]}'


def _select_primary_choice(choices: list[Dict[str, Any]]) -> Dict[str, Any] | None:
    """Return the candidate that owns the conversation history (candidate 0).

    An explicit ``index == 0`` wins over unindexed siblings. When no choice is
    explicitly index 0, the first unindexed choice keeps compatibility with
    servers that omit ``index``. Only one candidate is ever returned, so
    ambiguous or duplicate entries are never concatenated into the history.
    """
    unindexed: Dict[str, Any] | None = None
    for choice in choices:
        index = choice.get('index')
        if index == 0:
            return choice
        if index is None and unindexed is None:
            unindexed = choice
    return unindexed


class StreamedResponseHandler:
    """Handles streaming HTTP responses by accumulating chunks until complete
    messages are available."""

    def __init__(self):
        self.buffer = ''
        # Skip invalid bytes in place so only the stream's leading BOM is stripped.
        self.decoder = codecs.getincrementaldecoder('utf-8-sig')(errors='ignore')
        self._last_chunk_ended_with_cr = False

    @staticmethod
    def _extract_sse_payload(message: str) -> str | None:
        """Extract and flatten the 'data:' field(s) from an SSE message block.

        SSE message blocks may contain multiple fields (id:, event:, retry:,
        data:, ...). Only the 'data:' field(s) carry the JSON payload; other
        fields are metadata and must be skipped, otherwise they would be fed
        into ``json.loads`` and raise ``JSONDecodeError``. Multiple 'data:'
        lines are flattened into a single line so downstream consumers that
        only recognize one leading 'data:' prefix (e.g. this class itself and
        ``_extract_sse_data`` in ``openai_responses_api.py``) don't silently
        drop continuation lines.
        """
        data_values: list[str] = []
        # SSE lines use CR/LF only; splitlines() also splits valid JSON characters
        # such as U+0085, U+2028, and U+2029.
        for line in message.strip().split('\n'):
            if line.startswith('data:'):
                data_values.append(line.removeprefix('data:').lstrip(' '))

        if not data_values:
            return None
        payload = ''.join(data_values).strip()
        return f'data: {payload}' if payload else None

    def add_chunk(self, chunk_bytes: bytes) -> list[str]:
        """Add a chunk of bytes to the buffer and return any complete
        messages."""
        chunk_str = self.decoder.decode(chunk_bytes, final=False)
        # SSE permits CR, LF and CRLF. A CR already ends a line; suppress its
        # following LF even when the pair straddles HTTP chunks. Empty decoder
        # output (including a partial UTF-8 sequence) must retain that state.
        if chunk_str:
            ends_with_cr = chunk_str.endswith('\r')
            if self._last_chunk_ended_with_cr and chunk_str.startswith('\n'):
                chunk_str = chunk_str[1:]
            self._last_chunk_ended_with_cr = ends_with_cr
            self.buffer += chunk_str.replace('\r\n', '\n').replace('\r', '\n')

        messages = []

        # Split by double newlines (SSE message separator)
        while '\n\n' in self.buffer:
            message, self.buffer = self.buffer.split('\n\n', 1)
            normalized_message = self._extract_sse_payload(message)
            if normalized_message:
                messages.append(normalized_message)

        # If self.buffer is not empty, check if it is a complete message by
        # extracting the 'data:' field(s) and checking if it is valid JSON.
        # This must reuse the same extraction as above, otherwise a leftover
        # chunk that starts with metadata fields (id:/event:) instead of
        # 'data:' would get stuck in the buffer forever when the stream ends
        # without a trailing "\n\n" separator.
        normalized_buffer = self._extract_sse_payload(self.buffer)
        if normalized_buffer:
            message_content = normalized_buffer.removeprefix('data:').strip()
            if message_content == '[DONE]':
                messages.append(normalized_buffer)
                self.buffer = ''
            elif message_content:
                try:
                    json.loads(message_content)
                    messages.append(normalized_buffer)
                    self.buffer = ''
                except json.JSONDecodeError:
                    # Incomplete JSON, wait for more chunks.
                    pass

        return messages

    def has_incomplete_json_object(self) -> bool:
        """Check for an unfinished object at EOF without rejecting sentinels such as [END]."""
        # add_chunk already emits complete JSON even without a trailing blank line.
        payload = self._extract_sse_payload(self.buffer)
        return payload is not None and payload.removeprefix('data:').lstrip().startswith('{')


class DefaultApiPlugin(ApiPluginBase):
    """Default implementation of API plugin with common HTTP handling methods."""

    def __init__(self, param: Arguments):
        super().__init__(param)

    async def process_request(
        self, client_session: aiohttp.ClientSession, url: str, headers: Dict, body: Dict
    ) -> BenchmarkData:
        """Process the HTTP request and handle the response.

        Args:
            client_session: The aiohttp client session
            url: The request URL
            headers: The request headers
            body: The request body

        Returns:
            BenchmarkData: Aggregated benchmarking data for the request/response.
        """
        headers = {'Content-Type': 'application/json', **headers}
        data = json.dumps(body, ensure_ascii=False)  # serialize to JSON

        output = BenchmarkData()
        generated_text = ''
        st = time.perf_counter()
        output.start_time = st
        output.request = data
        most_recent_timestamp = st
        last_output_timestamp: float | None = None
        try:
            async with client_session.post(url=url, data=data, headers=headers) as response:
                content_type = response.headers.get('Content-Type', '')
                if response.status == 200:
                    # Handle streaming responses (SSE)
                    if 'text/event-stream' in content_type:
                        output.is_stream = True
                        handler = StreamedResponseHandler()
                        has_response_event = False
                        async for chunk_bytes in response.content.iter_any():
                            if not chunk_bytes:
                                continue

                            messages = handler.add_chunk(chunk_bytes)
                            for message in messages:
                                # NOTE: SSE comments (often used as pings) start with
                                # a colon. These are not JSON data payload and should
                                # be skipped.
                                if message.startswith(':'):
                                    continue

                                chunk = message.removeprefix('data:').strip()

                                # Skip non-JSON payloads (stream terminators like "[DONE]"), not data chunks.
                                try:
                                    data = json.loads(chunk)
                                except json.JSONDecodeError:
                                    continue

                                timestamp = time.perf_counter()

                                # A server that fails after sending HTTP 200 (vLLM, SGLang) reports the error
                                # in-band as `{"error": {...}}` or `{"object": "error", ...}`.
                                if data.get('error') is not None or data.get('object') == 'error':
                                    output.error = json.dumps(data, ensure_ascii=False)

                                appended = False
                                if choices := data.get('choices'):
                                    has_response_event = True
                                    if _choices_are_malformed(choices):
                                        output.error = _malformed_choices_error(choices)
                                    else:
                                        # With `n > 1` a single SSE event may carry several candidates, and
                                        # their order is not guaranteed. Keep the conversation history on
                                        # candidate 0 only, while any candidate's output starts the clock.
                                        primary_choice = _select_primary_choice(choices)
                                        primary_content = ''
                                        has_output = False
                                        for choice in choices:
                                            if data.get('object') == 'text_completion':
                                                content = choice.get('text') or ''
                                                choice_has_output = bool(content)
                                            else:
                                                content, choice_has_output = _parse_chat_delta(choice.get('delta', {}))
                                            if choice is primary_choice:
                                                primary_content = content
                                            has_output = has_output or choice_has_output
                                        if has_output:
                                            # First token
                                            if last_output_timestamp is None:
                                                output.first_chunk_latency = timestamp - st

                                            # Decoding phase
                                            else:
                                                output.inter_chunk_latency.append(timestamp - last_output_timestamp)

                                            last_output_timestamp = timestamp
                                        if last_output_timestamp is not None:
                                            # An empty delta after the first output is still a decode step
                                            # (a partial multi-byte token, the EOS step).
                                            output.n_decode_chunks += 1

                                        generated_text += primary_content
                                        output.response_messages.append(data)
                                        appended = True
                                if usage := data.get('usage'):
                                    has_response_event = True
                                    output.prompt_tokens = usage.get('prompt_tokens')
                                    output.completion_tokens = usage.get('completion_tokens')
                                    # Extract real cached tokens from prompt_tokens_details
                                    _details = usage.get('prompt_tokens_details')
                                    if _details and isinstance(_details, dict):
                                        _cached = _details.get('cached_tokens')
                                        if _cached is not None:
                                            output.real_cached_tokens = _cached
                                    if not appended:
                                        output.response_messages.append(data)

                                most_recent_timestamp = timestamp

                        if not has_response_event and output.error is None:
                            output.error = 'SSE stream ended without any choices or usage events.'
                            # Empty streams have no data timestamp, but their wait still contributes to wall time.
                            most_recent_timestamp = time.perf_counter()
                        elif output.error is None and handler.has_incomplete_json_object():
                            output.error = 'SSE stream ended with an incomplete JSON object.'
                            most_recent_timestamp = time.perf_counter()

                        output.generated_text = generated_text
                        output.success = output.error is None
                        output.completed_time = most_recent_timestamp
                        output.query_latency = most_recent_timestamp - st

                    # Handle non-stream JSON responses
                    elif 'application/json' in content_type or 'application/' in content_type:
                        payload: Any
                        try:
                            payload = await response.json()
                        except aiohttp.ContentTypeError:
                            # Other application/* types may carry plain text.
                            payload = await response.text()
                        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
                            output.error = f'Invalid JSON response: {exc}'
                            payload = ''
                        if payload is None:
                            # aiohttp also returns None for an empty or whitespace-only body.
                            output.error = 'Empty or null JSON response.'
                            payload = ''

                        timestamp = time.perf_counter()
                        output.completed_time = timestamp
                        output.query_latency = timestamp - st
                        # For non-stream, first chunk equals full latency
                        output.first_chunk_latency = output.query_latency

                        if isinstance(payload, dict):
                            # Extract generated text from choices
                            text = ''
                            if choices := payload.get('choices'):
                                if _choices_are_malformed(choices):
                                    output.error = _malformed_choices_error(choices)
                                else:
                                    # Candidate 0 owns the conversation history, as in the streaming branch.
                                    first = _select_primary_choice(choices) or {}
                                    # Chat Completions format
                                    msg = first.get('message') or {}
                                    if isinstance(msg, dict) and msg.get('content') is not None:
                                        text = (msg.get('content') or '') + (msg.get('reasoning_content') or '')
                                    else:
                                        # Legacy Completions format
                                        text = first.get('text') or ''
                            generated_text = text

                            # Extract usage if provided
                            if usage := payload.get('usage'):
                                output.prompt_tokens = usage.get('prompt_tokens')
                                output.completion_tokens = usage.get('completion_tokens')
                                # Extract real cached tokens from prompt_tokens_details
                                _details = usage.get('prompt_tokens_details')
                                if _details and isinstance(_details, dict):
                                    _cached = _details.get('cached_tokens')
                                    if _cached is not None:
                                        output.real_cached_tokens = _cached

                            output.response_messages.append(payload)
                        else:
                            generated_text = str(payload)

                        output.generated_text = generated_text
                        # A server that fails after sending HTTP 200 (vLLM, SGLang) reports
                        # the error in-band as `{"error": {...}}` or `{"object": "error", ...}`.
                        # The streaming branch already guards this (see #1906/#1918); the non-stream
                        # JSON branch must not unconditionally count such a body as success.
                        if isinstance(payload, dict) and (
                            payload.get('error') is not None or payload.get('object') == 'error'
                        ):
                            output.error = json.dumps(payload, ensure_ascii=False)
                        output.success = output.error is None

                    else:
                        # Unknown successful content-type: read as text
                        raw = await response.text()
                        timestamp = time.perf_counter()
                        output.completed_time = timestamp
                        output.query_latency = timestamp - st
                        output.first_chunk_latency = output.query_latency
                        output.generated_text = raw
                        output.response_messages.append(raw)
                        output.success = True
                else:
                    # Try to parse structured error, fallback to reason/text
                    output.status_code = response.status
                    try:
                        err_payload = await response.json()
                        output.error = json.dumps(err_payload, ensure_ascii=False)
                    except Exception:
                        try:
                            output.error = await response.text()
                        except Exception:
                            output.error = response.reason or ''
                    output.success = False
        except Exception:
            output.success = False
            exc_info = sys.exc_info()
            output.error = ''.join(traceback.format_exception(*exc_info))
            logger.error(output.error)

        # Fall back to request body — response may not have been SSE (or arrived at all).
        if not output.success and not output.is_stream:
            output.is_stream = is_stream_body(body)

        return output
