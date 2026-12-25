"""Replay a local 16 kHz mono PCM16 WAV through the opt-in ASR perf adapter."""

import base64
import hashlib
import json
import re
import struct
from pathlib import Path
from typing import Any

from evalscope.perf.arguments import Arguments
from evalscope.perf.plugin.datasets.base import DatasetPluginBase
from evalscope.perf.plugin.datasets.dataset_args import ASRAudioArgs
from evalscope.perf.plugin.registry import register_dataset


@register_dataset('asr_audio')
class ASRAudioDataset(DatasetPluginBase):
    """The same immutable WAV bytes are sent on each scheduled perf request."""

    args_schema = ASRAudioArgs
    provides_arrival_schedule = False

    @property
    def audio_seconds(self) -> float:
        """Account for every verified full pass, without changing the sent WAV."""
        return self.seconds * (getattr(self.dataset_args, 'repeat', None) or 1)

    def __init__(self, query_parameters: Arguments):
        super().__init__(query_parameters)
        if query_parameters.api != 'asr':
            raise ValueError('asr_audio requires --api asr.')
        if query_parameters.tokenize_prompt or query_parameters.scenario is not None:
            raise ValueError('asr_audio does not tokenize prompts or use agent scenarios.')
        if query_parameters.prompt or query_parameters.open_loop or query_parameters.multi_turn:
            raise ValueError('asr_audio requires direct closed-loop requests without prompt text.')
        if query_parameters.sla_auto_tune or query_parameters.warmup_num != 0:
            raise ValueError('asr_audio does not support SLA tuning or warmup.')
        path = query_parameters.dataset_path
        if not path:
            raise ValueError('asr_audio requires --dataset-path pointing to a PCM WAV.')
        dataset_args = self.dataset_args
        if dataset_args.protocol not in ('qwen', 'vibevoice'):
            raise ValueError('ASR protocol must be qwen or vibevoice.')
        if not isinstance(dataset_args.reference, str) or not dataset_args.reference.strip():
            raise ValueError('ASR runs require a non-empty reference for WER grading.')
        self.path = Path(path)
        self.raw = self.path.read_bytes()
        try:
            if len(self.raw) < 12 or self.raw[:4] != b'RIFF' or self.raw[8:12] != b'WAVE':
                raise ValueError('Expected a RIFF WAVE container.')
            offset = 12
            fmt = None
            while offset + 8 <= len(self.raw):
                tag, size = struct.unpack_from('<4sI', self.raw, offset)
                payload = self.raw[offset + 8 : offset + 8 + size]
                if len(payload) != size:
                    raise ValueError(f'Truncated WAV chunk {tag!r}.')
                if tag == b'fmt ':
                    if len(payload) < 16:
                        raise ValueError('Truncated WAV format block.')
                    fmt = struct.unpack_from('<HHIIHH', payload)
                elif tag == b'data' and fmt is not None:
                    encoding, channels, rate, _, block, bits = fmt
                    if encoding != 1 or bits != 16 or channels != 1 or rate < 1 or block != 2:
                        raise ValueError('Provide uncompressed mono PCM16 WAV, not compressed or arbitrary input.')
                    if rate != 16000:
                        raise ValueError('ASR audio must be sampled at 16 kHz.')
                    self.rate, self.channels, self.width = rate, channels, bits // 8
                    trailing = self.raw[offset + 8 + size :]
                    if trailing:
                        raise ValueError('The WAV has trailing bytes after its PCM block.')
                    self.pcm = payload
                    self.frames = len(payload) // block
                    if not self.frames or len(payload) % block:
                        raise ValueError('The WAV PCM block is empty or truncated.')
                    break
                offset += 8 + size + size % 2
            else:
                raise ValueError('The WAV has no PCM data block after a valid fmt block.')
        except struct.error as exc:
            raise ValueError(f'Could not read prepared WAV {self.path}: {exc}') from exc
        self.seconds = self.frames / self.rate
        self.digest = hashlib.sha256(self.raw).hexdigest()
        self.meta: dict[str, str] = {}

    def build_wire_body(self, args: Arguments, spec: ASRAudioArgs) -> dict[str, str]:
        if spec.protocol == 'qwen':
            boundary = args.name or args.model or 'locust-asr-transcriptions'
            if not re.fullmatch(r'[a-z0-9._-]+', boundary):
                raise ValueError('Qwen multipart name must be a simple boundary token.')
            fields = {'model': spec.model or args.model or 'qwen3-asr', 'response_format': 'json'}
            self.wire = (
                b''.join(
                    f'--{boundary}\r\nContent-Disposition: form-data; name="{key}"\r\n\r\n{value}\r\n'.encode('utf-8')
                    for key, value in fields.items()
                )
                + (
                    f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="audio.wav"\r\n'
                    'Content-Type: audio/wav\r\n\r\n'
                ).encode('ascii')
                + self.raw
                + f'\r\n--{boundary}--\r\n'.encode('ascii')
            )
            return {'Content-Type': f'multipart/form-data; boundary={boundary}', 'X-ASR-Prepared': 'wav'}
        if spec.protocol == 'vibevoice':
            prompt = (
                f'This is a {self.seconds:.2f} seconds audio, please transcribe it with these keys: '
                'Start time, End time, Speaker ID, Content\nLanguage: en'
            )
            body = {
                'model': args.model or 'vibevoice',
                'temperature': 0,
                'max_tokens': spec.max_tokens or args.max_tokens or 512,
                'stream': False,
                'ignore_eos': False,
                'messages': [
                    {
                        'role': 'user',
                        'content': [
                            {
                                'type': 'input_audio',
                                'input_audio': {'data': base64.b64encode(self.raw).decode('ascii'), 'format': 'wav'},
                            },
                            {'type': 'text', 'text': prompt},
                        ],
                    }
                ],
            }
            self.wire = json.dumps(body, ensure_ascii=False).encode('utf-8')
            return {'Content-Type': 'application/json', 'X-ASR-Prepared': 'wav'}
        raise ValueError(f'Unsupported ASR protocol {spec.protocol}; use --api asr.')

    def prepare(self, args: Arguments) -> None:
        self.args = args
        self.meta = self.build_wire_body(args, self.dataset_args)

    def build_messages(self) -> list[bytes]:
        # The stock worker may construct a fresh dataset plugin which reads mmap
        # prepared items in threads. All items refer to the original immutable bytes.
        return [self.raw] * self.query_parameters.total_count

    def as_request(self, args: Arguments, request_id: str) -> dict[str, Any]:
        """Create metadata for every native build_request without sharing mutable keys."""
        if not hasattr(self, 'wire') or self.args is not args:
            self.prepare(args)
        return {'_asr_run': self, '_asr_id': request_id, '_asr_wire': self.wire, '_asr_headers': dict(self.meta)}
