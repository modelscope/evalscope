import json
import time
from collections import defaultdict
from typing import Any, Dict, List, Tuple, Union

import aiohttp

from evalscope.models.utils.openai_responses import (
    normalize_responses_input,
    response_text_from_dict,
    response_usage_from_dict,
)
from evalscope.perf.arguments import Arguments
from evalscope.perf.multi_turn_args import _sample_int_or_range
from evalscope.perf.plugin.api.default_api import DefaultApiPlugin, StreamedResponseHandler
from evalscope.perf.plugin.datasets.utils import load_tokenizer
from evalscope.perf.plugin.registry import register_api
from evalscope.perf.utils.benchmark_util import BenchmarkData, is_stream_body
from evalscope.utils.logger import get_logger

logger = get_logger()


@register_api(['openai_responses', 'openai_response', 'responses'])
class OpenAIResponsesPlugin(DefaultApiPlugin):
    """OpenAI official Responses API plugin."""

    def __init__(self, param: Arguments, *, tokenizer: Any = None):
        super().__init__(param=param)
        self.tokenizer = tokenizer
        if tokenizer is None and param.tokenizer_path is not None:
            self.tokenizer = load_tokenizer(param.tokenizer_path)

    def build_request(self, messages: Union[List[Dict], str, Dict], param: Arguments = None) -> Dict:
        param = param or self.param
        try:
            if param.query_template is not None:
                query = self._load_query_template(param.query_template)
                query['input'] = normalize_responses_input(messages)
            elif isinstance(messages, dict):
                query = dict(messages)
                if 'messages' in query and 'input' not in query:
                    query['input'] = normalize_responses_input(query.pop('messages'))
                return self._compose_query_from_parameter(query, param, preserve_existing=True)
            else:
                query = {'input': normalize_responses_input(messages)}
            return self._compose_query_from_parameter(query, param)
        except Exception as e:
            logger.exception(e)
            return None

    def parse_responses(self, responses: List[Dict], request: str = None, **kwargs) -> Tuple[int, int]:
        if not responses:
            logger.error('Received empty response list (responses=[]) from OpenAI Responses API.')
            return 0, 0

        for response in reversed(responses):
            payload = response.get('response', response)
            usage = _usable_usage(payload)
            if usage is not None:
                return usage

        if self.tokenizer is None:
            raise ValueError(
                'Error: Unable to retrieve usage information from OpenAI Responses API response and no tokenizer was '
                'specified. Please ensure the API returns usage or set --tokenizer-path.'
            )

        input_tokens = self._count_input_tokens(request)
        output_tokens = 0
        for idx, choice_contents in self._collect_output_text(responses).items():
            output_tokens += len(self.tokenizer.encode(''.join(choice_contents), add_special_tokens=False))
        return input_tokens, output_tokens

    async def process_request(
        self, client_session: aiohttp.ClientSession, url: str, headers: Dict, body: Dict
    ) -> BenchmarkData:
        """Collect response metrics, preserving protocol errors as failed requests."""
        headers = {'Content-Type': 'application/json', **headers}
        data = json.dumps(body, ensure_ascii=False)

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
                if response.status != 200:
                    output.status_code = response.status
                    try:
                        err_payload = await response.json()
                        output.error = json.dumps(err_payload, ensure_ascii=False)
                    except Exception:
                        output.error = await response.text()
                    output.success = False
                    # No SSE response; classify from request body.
                    if not output.is_stream:
                        output.is_stream = is_stream_body(body)
                    return output

                if 'text/event-stream' in content_type:
                    output.is_stream = True
                    handler = StreamedResponseHandler()
                    stream_failed = False
                    stream_finished = False
                    async for chunk_bytes in response.content.iter_any():
                        if not chunk_bytes:
                            continue
                        messages = handler.add_chunk(chunk_bytes)
                        for message in messages:
                            if message.startswith(':'):
                                continue
                            chunk = _extract_sse_data(message)
                            if not chunk:
                                continue

                            # Skip non-JSON payloads (stream terminators like "[DONE]"), not data chunks.
                            try:
                                payload = json.loads(chunk)
                            except json.JSONDecodeError:
                                continue

                            timestamp = time.perf_counter()
                            event_type = payload.get('type')
                            delta = payload.get('delta') or ''
                            if event_type in _OUTPUT_EVENT_TYPES and delta:
                                if last_output_timestamp is None:
                                    output.first_chunk_latency = timestamp - st
                                else:
                                    output.inter_chunk_latency.append(timestamp - last_output_timestamp)
                                last_output_timestamp = timestamp
                                if event_type in _DELTA_EVENT_TYPES:
                                    generated_text += delta
                            elif event_type in ('response.completed', 'response.incomplete'):
                                stream_finished = True
                                response_payload = payload.get('response')
                                if not isinstance(response_payload, dict):
                                    stream_failed = True
                                    output.error = (
                                        f'Unusable Responses API result: {json.dumps(payload, ensure_ascii=False)}'
                                    )
                                else:
                                    if (
                                        response_payload.get('status') == 'failed'
                                        or response_payload.get('error') is not None
                                        or response_payload.get('object') == 'error'
                                    ):
                                        stream_failed = True
                                        output.error = json.dumps(response_payload, ensure_ascii=False)
                                    usage = _usable_usage(response_payload)
                                    if usage is not None:
                                        output.prompt_tokens, output.completion_tokens = usage
                                        self._set_cached_tokens(output, response_payload.get('usage', {}))
                                    if not generated_text:
                                        generated_text = response_text_from_dict(response_payload)
                            elif event_type in ('response.failed', 'error'):
                                stream_failed = True
                                output.error = json.dumps(payload.get('response', payload), ensure_ascii=False)

                            output.response_messages.append(payload)
                            most_recent_timestamp = timestamp

                    if not stream_failed and not stream_finished:
                        stream_failed = True
                        output.error = 'Responses SSE stream ended without a terminal response event.'
                        most_recent_timestamp = time.perf_counter()
                    elif (
                        not stream_failed
                        and (output.prompt_tokens is None or output.completion_tokens is None)
                        and self.tokenizer is None
                    ):
                        stream_failed = True
                        output.error = (
                            'Responses API result has no usable token counts in usage and no tokenizer was specified. '
                            'Please ensure the API returns usage or set --tokenizer-path.'
                        )

                    output.generated_text = generated_text
                    output.success = not stream_failed
                    output.completed_time = most_recent_timestamp
                    output.query_latency = most_recent_timestamp - st
                    return output

                payload: Any
                try:
                    payload = await response.json()
                except Exception:
                    payload = await response.text()

                timestamp = time.perf_counter()
                output.completed_time = timestamp
                output.query_latency = timestamp - st
                output.first_chunk_latency = output.query_latency

                if not isinstance(payload, dict):
                    details = payload if isinstance(payload, str) else json.dumps(payload, ensure_ascii=False)
                    output.error = f'Expected a JSON object from the Responses API, received: {details}'
                    output.success = False
                    output.is_stream = is_stream_body(body)
                    return output

                if (
                    payload.get('status') == 'failed'
                    or payload.get('error') is not None
                    or payload.get('object') == 'error'
                ):
                    output.error = json.dumps(payload, ensure_ascii=False)
                elif not self._is_usable_response(payload):
                    output.error = f'Unusable Responses API result: {json.dumps(payload, ensure_ascii=False)}'
                usage = _usable_usage(payload)
                if output.error is None and usage is None and self.tokenizer is None:
                    output.error = (
                        'Responses API result has no usable token counts in usage and no tokenizer was specified. '
                        'Please ensure the API returns usage or set --tokenizer-path.'
                    )
                output.generated_text = response_text_from_dict(payload)
                if usage is not None:
                    output.prompt_tokens, output.completion_tokens = usage
                    self._set_cached_tokens(output, payload.get('usage', {}))
                output.response_messages.append(payload)
                output.success = output.error is None
                return output
        except Exception:
            import sys
            import traceback

            output.success = False
            output.error = ''.join(traceback.format_exception(*sys.exc_info()))
            logger.error(output.error)
            # Response may not have arrived; classify from request body.
            if not output.is_stream:
                output.is_stream = is_stream_body(body)
            return output

    @staticmethod
    def _is_usable_response(payload: Dict[str, Any]) -> bool:
        """Whether a non-streaming body is a finished Responses result (completed or token-limited)."""
        status = payload.get('status')
        if status is not None and status not in ('completed', 'incomplete'):
            return False
        return isinstance(payload.get('output'), list) or response_usage_from_dict(payload) is not None

    @staticmethod
    def _load_query_template(query_template: str) -> Dict:
        if query_template.startswith('@'):
            file_path = query_template[1:]
            with open(file_path, 'r', encoding='utf-8') as file:
                return json.load(file)
        return json.loads(query_template)

    @staticmethod
    def _set_cached_tokens(output: Any, usage: Dict[str, Any]) -> None:
        details = usage.get('input_tokens_details') or usage.get('prompt_tokens_details')
        if details and isinstance(details, dict):
            cached = details.get('cached_tokens')
            if cached is not None:
                output.real_cached_tokens = cached

    def _compose_query_from_parameter(self, payload: Dict, param: Arguments, preserve_existing: bool = False) -> Dict:
        def _set(key: str, value: Any) -> None:
            if preserve_existing:
                payload.setdefault(key, value)
            else:
                payload[key] = value

        if param.model is not None:
            _set('model', param.model)
        if param.max_tokens is not None:
            _set('max_output_tokens', _sample_int_or_range(param.max_tokens))
        if param.stream is not None:
            _set('stream', param.stream)
        if param.temperature is not None:
            _set('temperature', param.temperature)
        if param.top_p is not None:
            _set('top_p', param.top_p)
        if param.n_choices is not None and param.n_choices > 1:
            logger.warning('OpenAI Responses API does not support n_choices > 1; ignoring --n-choices.')
        if param.extra_args is not None:
            for key, value in param.extra_args.items():
                _set(key, value)
        return payload

    def set_request_max_tokens(self, request: Dict, max_tokens: int) -> None:
        request['max_output_tokens'] = max_tokens

    def _count_input_tokens(self, request_str: str) -> int:
        request = json.loads(request_str)
        input_value = request.get('input', '')
        return self._count_input_value(request.get('instructions')) + self._count_input_value(input_value)

    def _count_input_value(self, value: Any) -> int:
        if isinstance(value, str):
            return len(self.tokenizer.encode(value, add_special_tokens=False))
        if isinstance(value, list):
            return sum(self._count_input_value(item) for item in value)
        if not isinstance(value, dict):
            return 0
        if value.get('type') == 'function_call_output':
            return self._count_input_value(value.get('output'))
        if isinstance(value.get('content'), str):
            return self._count_input_value(value['content'])
        if isinstance(value.get('content'), list):
            return self._count_input_value(value['content'])
        if value.get('type') in ('input_text', 'output_text'):
            return len(self.tokenizer.encode(value.get('text', ''), add_special_tokens=False))
        return 0

    @staticmethod
    def _collect_output_text(responses: List[Dict]) -> Dict[int, List[str]]:
        contents = defaultdict(list)
        has_delta = any(response.get('type') in _DELTA_EVENT_TYPES for response in responses)
        for response in responses:
            if response.get('type') in _DELTA_EVENT_TYPES:
                contents[0].append(response.get('delta') or '')
            elif not has_delta:
                inner = response.get('response')
                payload = inner if isinstance(inner, dict) else response
                text = response_text_from_dict(payload) if isinstance(payload, dict) else ''
                if text:
                    contents[0].append(text)
        return contents


_DELTA_EVENT_TYPES = {
    'response.output_text.delta',
    'response.refusal.delta',
    'response.reasoning_text.delta',
    'response.reasoning_summary_text.delta',
}
# Tool-call arguments are output too, but they only affect timing: they are not text the model returned.
_OUTPUT_EVENT_TYPES = _DELTA_EVENT_TYPES | {'response.function_call_arguments.delta'}


def _usable_usage(payload: Any) -> Tuple[int, int] | None:
    """Return (input, output) token counts if usage reports both as non-negative integers."""
    if not isinstance(payload, dict):
        return None
    usage = payload.get('usage')
    if not isinstance(usage, dict):
        return None
    for keys in (('input_tokens', 'output_tokens'), ('prompt_tokens', 'completion_tokens')):
        counts = tuple(usage.get(key) for key in keys)
        if all(type(count) is int and count >= 0 for count in counts):
            return counts
    return None


def _extract_sse_data(message: str) -> str:
    data_lines = []
    # SSE lines use CR/LF only; preserve other Unicode line separators in JSON.
    for line in message.split('\n'):
        line = line.strip()
        if not line or line.startswith(':'):
            continue
        if line.startswith('data:'):
            data_lines.append(line.removeprefix('data:').strip())
    if data_lines:
        return '\n'.join(data_lines).strip()
    return message.removeprefix('data:').strip()
