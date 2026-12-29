"""OpenAI-compatible multipart audio transcription for independent perf requests."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import aiohttp

from evalscope.perf.arguments import Arguments
from evalscope.perf.plugin.api.base import ApiPluginBase
from evalscope.perf.utils.benchmark_util import BenchmarkData

MAX_AUDIO_BYTES = 25 * 1024 * 1024


class OpenAIAudioRequest(ApiPluginBase):
    """Upload one file to /audio/transcriptions using the standard perf scheduler.

    Dataset records are JSON objects with a local ``file`` or ``audio_file`` path.
    Use the regular ``openai`` API with JSONL records containing an audio file.
    A relative path is rooted at ``--dataset-path``. Records may carry ``model``,
    ``language``, ``prompt``, ``temperature`` and other optional form fields.
    """

    def __init__(self, param: Arguments) -> None:
        super().__init__(param)
        if param.stream or param.tokenize_prompt or param.multi_turn or param.apply_chat_template:
            raise ValueError('Audio transcription perf is single-shot and non-streaming.')
        if param.query_template or param.tokenizer_path:
            raise ValueError('Use transcription fields in dataset records, not a query template or tokenizer.')
        self.tokenizer = None

    def build_request(self, messages: Any, param: Arguments = None) -> Dict[str, Any]:
        """Resolve a transcribed file without requiring an encoder tokenizer."""
        param = param or self.param
        if not isinstance(messages, dict) or any(key in messages for key in ('messages', 'input', 'prompt')):
            raise ValueError('Audio transcription requires JSONL objects with file or audio_file.')
        body = dict(messages)
        file_ref = body.pop('audio_file', body.pop('file', None))
        if not isinstance(file_ref, (str, Path)) or not str(file_ref):
            raise ValueError('Audio transcription requires file or audio_file in each JSONL record.')
        if param.dataset_path:
            root = Path(param.dataset_path).resolve()
            root = root if root.is_dir() else root.parent
            audio_path = (root / file_ref).resolve()
            if not audio_path.is_relative_to(root):
                raise ValueError('Audio files must stay within the dataset directory.')
            file_ref = str(audio_path)
        else:
            file_ref = str(Path(file_ref).resolve())
        body['file'] = file_ref
        body['stream'] = False
        if param.model:
            body['model'] = param.model
        if not body.get('model'):
            raise ValueError('Audio transcription requires a model name.')
        for field in ('filename', 'language', 'prompt', 'response_format', 'timestamp_granularities', 'temperature'):
            if field in body and not isinstance(body[field], (str, int, float)):
                raise ValueError(f'{field} must be a scalar in a transcription request.')
        return body

    def parse_responses(self, responses: Any, request: Optional[str] = None, **kwargs: Any) -> Tuple[int, int]:
        """Use only reported token counts; duration usage is not token usage."""
        if not responses:
            return 0, 0
        usage = responses[-1].get('usage') or {}
        if not isinstance(usage, dict) or usage.get('type') == 'duration':
            return 0, 0
        return int(usage.get('prompt_tokens', 0) or 0), int(usage.get('completion_tokens', 0) or 0)

    async def process_request(
        self, client_session: aiohttp.ClientSession, url: str, headers: Dict, body: Dict
    ) -> BenchmarkData:
        """Post a local file as multipart without mutating the prepared request."""
        started = time.perf_counter()
        result = BenchmarkData(start_time=started, is_stream=False)
        try:
            path = Path(body['file'])
            size = path.stat().st_size
            if not 0 < size <= MAX_AUDIO_BYTES:
                raise ValueError(f'Audio file size must be in 0..{MAX_AUDIO_BYTES} bytes.')
            metadata = {k: v for k, v in body.items() if k not in ('file', 'filename', 'stream')}
            result.request = json.dumps(
                {'model': body.get('model'), 'audio_bytes': size, 'filename': body.get('filename') or path.name},
                ensure_ascii=False,
            )
            form = aiohttp.FormData()
            for key, value in metadata.items():
                if value is not None:
                    form.add_field(key, str(value).lower() if isinstance(value, bool) else str(value))
            form.add_field(
                'file',
                path.read_bytes(),
                filename=body.get('filename') or path.name,
                content_type='application/octet-stream',
            )
            async with client_session.post(url=url, data=form, headers=headers) as response:
                result.status_code = response.status
                raw_response = await response.read()
            result.completed_time = max(started, time.perf_counter())
            content_type = response.headers.get('Content-Type', '').split(';', 1)[0].strip().lower()
            payload = None
            if content_type.endswith('/json') or content_type.endswith('+json'):
                try:
                    payload = json.loads(raw_response)
                except (ValueError, UnicodeDecodeError):
                    payload = None
            if response.status == 200:
                if isinstance(payload, dict):
                    result.response_messages = [payload]
                if isinstance(payload, dict) and (payload.get('error') is not None or payload.get('object') == 'error'):
                    result.error = json.dumps(payload, ensure_ascii=False)
                elif content_type == 'text/plain' and payload is None:
                    result.generated_text = raw_response.decode('utf-8')
                    result.success = True
                elif isinstance(payload, dict) and isinstance(payload.get('text'), str):
                    result.generated_text = payload['text']
                    result.success = True
                else:
                    result.error = 'Invalid transcription response: expected text or a JSON object with text.'
            else:
                result.error = raw_response.decode('utf-8', errors='replace')
        except Exception as exc:
            result.error = result.error or (f'{type(exc).__name__}: {exc}')
        result.completed_time = max(result.start_time, result.completed_time or time.perf_counter())
        result.query_latency = result.completed_time - result.start_time
        return result
