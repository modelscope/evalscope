"""Opt-in prepared-audio request handling for ``evalscope perf``."""

from __future__ import annotations

import asyncio
import json
import math
import time
import uuid
from dataclasses import dataclass
from typing import Any, Optional

import editdistance
from aiohttp import ClientError, ClientSession

from evalscope.perf.arguments import Arguments
from evalscope.perf.plugin.api.asr_text import normalized_units
from evalscope.perf.plugin.api.default_api import DefaultApiPlugin
from evalscope.perf.plugin.datasets.asr_audio import ASRAudioDataset
from evalscope.perf.plugin.registry import register_api
from evalscope.perf.utils.benchmark_util import BenchmarkData


@dataclass
class AttemptResult:
    """The result passed to the stock transport and what was observed on the wire."""

    data: BenchmarkData
    duration: float
    delivered: bool
    body_valid: bool
    protocol_valid: bool
    timestamps_valid: Optional[bool]
    quality_evaluated: bool
    reference_correct: bool
    edit_distance: Optional[int]
    reference_length: int
    error: Optional[str]


def inspect_transcript(payload: Any, spec: Any, duration: float) -> dict[str, Any]:
    """Inspect the named protocol and score a transcript when it exists, separately from delivery."""
    result: dict[str, Any] = {
        'text': None,
        'body_valid': False,
        'protocol_valid': False,
        'timestamps_valid': None,
        'quality_evaluated': False,
        'reference_correct': False,
        'edit_distance': None,
        'reference_length': 0,
        'error': None,
    }
    if not isinstance(payload, dict):
        result['error'] = 'invalid_native_response'
        return result

    def nonnegative_int(value: Any) -> bool:
        return type(value) is int and value >= 0

    def usage_ok(usage: Any) -> bool:
        if not isinstance(usage, dict):
            return False
        values = [usage.get(key) for key in ('prompt_tokens', 'completion_tokens', 'total_tokens')]
        return all(nonnegative_int(value) for value in values) and values[2] == values[0] + values[1]

    if spec.protocol == 'qwen':
        text, finish, usage = payload.get('text'), payload.get('finish_reason'), payload.get('usage')
        result.update(text=text, body_valid=isinstance(text, str) and bool(text.strip()))
        if isinstance(usage, dict) and usage.get('type') == 'duration':
            seconds = usage.get('seconds')
            usage_valid = type(seconds) in (int, float) and math.isfinite(seconds) and abs(seconds - duration) < 0.5
        else:
            usage_valid = usage_ok(usage)
        result['protocol_valid'] = result['body_valid'] and finish in ('stop', 'eos', None) and usage_valid
        if not result['protocol_valid']:
            result['error'] = 'missing_body_or_unexpected_stop_or_usage'
    elif spec.protocol == 'vibevoice':
        choices = payload.get('choices')
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
            result['error'] = 'invalid_native_response'
            return result
        choice = choices[0]
        message = choice.get('message')
        content = message.get('content') if isinstance(message, dict) else None
        if not isinstance(content, str):
            result['error'] = 'invalid_native_response'
            return result
        try:
            segments = json.loads(content)
        except ValueError:
            result['error'] = 'invalid_segment_json'
            return result
        if isinstance(segments, list):
            if not segments or not all(isinstance(s, dict) and isinstance(s.get('Content'), str) for s in segments):
                result['error'] = 'timestamps_or_segments_invalid'
                return result
            result['text'] = ' '.join(s['Content'] for s in segments) or None
            result['body_valid'] = bool(result['text'])
            timestamps_valid = all(
                type(s.get('Start')) in (int, float)
                and type(s.get('End')) in (int, float)
                and math.isfinite(s['Start'])
                and math.isfinite(s['End'])
                and 0 <= s['Start'] <= s['End'] <= duration
                for s in segments
            )
            speakers_valid = all(
                nonnegative_int(s.get('Speaker')) or nonnegative_int(s.get('Speaker ID')) for s in segments
            )
            result['timestamps_valid'] = bool(timestamps_valid and speakers_valid)
            # This is the named adapter's speaker/timestamp convention, not generic JSON validity.
            result['protocol_valid'] = bool(
                result['timestamps_valid'] and choice.get('finish_reason') == 'stop' and usage_ok(payload.get('usage'))
            )
            if not result['protocol_valid']:
                result['error'] = 'timestamps_or_segments_invalid'
        elif isinstance(segments, str) and segments.strip():
            result.update(
                text=segments, body_valid=True, timestamps_valid=False, error='timestamps_or_segments_invalid'
            )
        else:
            result['error'] = 'timestamps_or_segments_invalid'
    else:
        raise ValueError(f'Unsupported ASR protocol: {spec.protocol}')

    if result['body_valid']:
        expected = normalized_units(spec.reference, spec.language)
        predicted = normalized_units(result['text'], spec.language)
        if expected:
            distance = editdistance.eval(expected, predicted)
            result.update(
                quality_evaluated=True,
                reference_correct=distance == 0,
                edit_distance=distance,
                reference_length=len(expected),
            )
        else:
            result['error'] = 'invalid_reference'
    return result


@register_api('asr')
class ASRPlugin(DefaultApiPlugin):
    """Qwen multipart or VibeVoice audio chat on the stock closed-loop transport."""

    api_name = 'asr'

    def __init__(self, param: Arguments) -> None:
        super().__init__(param)
        self._session = uuid.uuid4().hex[:8]
        self._counter = 0
        self._finished: dict[str, AttemptResult] = {}

    @staticmethod
    def extract_body_meta(body: Any, headers: dict) -> tuple[dict, Optional[str]]:
        """Read the prepared envelope without interpreting or consuming its wire body."""
        if isinstance(body, dict) and '_asr_run' in body:
            if not isinstance(body['_asr_run'], ASRAudioDataset) or not isinstance(body.get('_asr_id'), str):
                raise ValueError('Expected a prepared ASR audio envelope.')
            user_headers = {k: v for k, v in headers.items() if k.lower() not in ('content-type', 'content-length')}
            return {**body['_asr_headers'], **user_headers}, body['_asr_id']
        if '_asr_run' in body:
            user_headers = {k: v for k, v in headers.items() if k.lower() not in ('content-type', 'content-length')}
            return {**body['_asr_headers'], **user_headers}, body['_asr_id']
        return DefaultApiPlugin.extract_body_meta(body, headers)

    def build_request(self, messages: Any, param: Optional[Arguments] = None) -> dict[str, Any]:
        """Create an independent attempt tied to its immutable WAV and configuration."""
        args = self.param if param is None else param
        if args is not self.param:
            raise ValueError('Use the Arguments bound to this API plugin.')
        dataset = args.__pydantic_private__.get('_asr_dataset')
        if not isinstance(dataset, ASRAudioDataset) or dataset.query_parameters is not args:
            dataset = ASRAudioDataset(args)
            args.__pydantic_private__['_asr_dataset'] = dataset
        dataset.prepare(args)
        self._counter += 1
        return {
            '_asr_run': dataset,
            '_asr_id': f'{self._session}-{self._counter:08d}',
            '_asr_wire': dataset.wire,
            '_asr_headers': dict(dataset.meta),
        }

    async def _send(self, session: ClientSession, url: str, headers: dict, body: dict) -> AttemptResult:
        dataset = body['_asr_run']
        if not isinstance(dataset, ASRAudioDataset) or dataset.query_parameters is not self.param:
            raise ValueError('Prepared audio does not match this plugin.')
        spec = dataset.dataset_args
        token = body['_asr_id']
        data = BenchmarkData(request_id=f'{token}:{uuid.uuid4().hex}', api='asr', is_stream=False, success=False)
        started = time.perf_counter_ns()
        data.start_time = started / 1e9
        status: Optional[int] = None
        payload: Any = None
        error: Optional[str] = None
        try:
            wire_headers = {**body['_asr_headers'], **headers}
            async with session.post(
                url=url, data=body['_asr_wire'], headers=wire_headers, allow_redirects=False
            ) as response:
                status = response.status
                data.request_headers = wire_headers
                # Read the full body for failure attribution, even for non-200 statuses.
                raw = await response.read()
                data.status_code = status
                if not raw.strip():
                    error = f'http_{status}' if status != 200 else 'empty_transcript_body'
                elif status != 200:
                    error = f'http_{status}'
                else:
                    try:
                        payload = json.loads(raw)
                    except (UnicodeDecodeError, ValueError):
                        payload = None
                        error = 'invalid_native_response'
                    else:
                        if isinstance(payload, dict) and payload.get('error') is not None:
                            error = 'invalid_native_response'
                data.response_messages = [payload] if payload is not None else []
                data.generated_text = (
                    payload.get('text', '')
                    if isinstance(payload, dict) and isinstance(payload.get('text'), str)
                    else ''
                )
        except (TimeoutError, asyncio.CancelledError, ClientError, OSError) as exc:
            error = f'transport_{type(exc).__name__}'
            data.error_type = type(exc).__name__
            if isinstance(exc, asyncio.CancelledError):
                raise
        ended = time.perf_counter_ns()
        data.completed_time = ended / 1e9
        duration = (ended - started) / 1e9
        data.query_latency = duration
        data.success = error is None
        data.error = error
        if status != 200:
            return AttemptResult(data, duration, False, False, False, None, False, False, None, 0, error)
        inspected = inspect_transcript(payload, spec, dataset.seconds)
        if error is not None:
            return AttemptResult(data, duration, True, False, False, None, False, False, None, 0, error)
        if inspected['text']:
            data.generated_text = inspected['text']
        return AttemptResult(
            data,
            duration,
            True,
            inspected['body_valid'],
            inspected['protocol_valid'],
            inspected['timestamps_valid'],
            inspected['quality_evaluated'],
            inspected['reference_correct'],
            inspected['edit_distance'],
            inspected['reference_length'],
            inspected['error'],
        )

    async def process_request(
        self, client_session: ClientSession, url: str, headers: dict, body: dict
    ) -> BenchmarkData:
        """Measure one attempt including a 200 response body that never completes."""
        if not isinstance(body, dict) or '_asr_run' not in body:
            raise ValueError('--api asr requires a prepared WAV request, not a startup prompt.')
        # Actual receipt window, independent of Python event-loop resume time.
        attempt = await self._send(client_session, url, headers, body)
        attempt.data._asr_attempt = attempt
        self._finished[attempt.data.request_id] = attempt
        return attempt.data

    def parse_responses(self, responses: Any, request: Any = None, **kwargs: Any) -> tuple[int, int]:
        return 0, 0
