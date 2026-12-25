"""Offline ASR perf regressions on generated PCM and local HTTP endpoints."""

from __future__ import annotations

import asyncio
import base64
import contextlib
import hashlib
import json
import math
import os
import struct
import uuid
import wave
from dataclasses import replace
from pathlib import Path
from typing import Any

import aiohttp
import pytest
from aiohttp import web

from evalscope.perf.arguments import Arguments, add_argument
from evalscope.perf.core.http_client import AioHttpClient
from evalscope.perf.main import run_perf_benchmark
from evalscope.perf.plugin.api.asr_api import ASRPlugin, AttemptResult, inspect_transcript
from evalscope.perf.plugin.datasets.asr_audio import ASRAudioDataset
from evalscope.perf.plugin.datasets.dataset_args import ASRAudioArgs
from evalscope.perf.utils.db_util import get_percentile_results, summary_result
from evalscope.perf.utils.perf_models import BenchmarkSummary, PercentileResult

REF = 'Hello world'


def wav(path: Path, *, duration_ms: int = 40, channels: int = 1, width: int = 2) -> Path:
    """Deterministic PCM; a sine or silence is only a transport sentinel."""
    frames = 16000 * duration_ms // 1000
    samples = [int(6000 * math.sin(2 * math.pi * 440 * n / 16000)) for n in range(frames)]
    data = struct.pack(f'<{frames}h', *samples) if channels == 1 else struct.pack(
        f'<{frames * channels}h', *[sample for value in samples for sample in (value, -value)]
    )
    with wave.open(str(path), 'wb') as stream:
        stream.setnchannels(channels)
        stream.setsampwidth(width)
        stream.setframerate(16000)
        stream.writeframes(data)
    return path


def arguments(path: Path, output: Path, protocol: str = 'qwen', **kwargs: Any) -> Arguments:
    return Arguments(
        model='asr-test', api='asr', dataset='asr_audio', dataset_path=str(path),
        dataset_args={'reference': REF, 'protocol': protocol, **kwargs.pop('dataset_args', {})},
        **{
            'number': [2], 'parallel': [2], 'rate': [-1.0],
            'url': 'http://127.0.0.1:1/v1/audio/transcriptions', **kwargs,
        }, warmup_num=0, no_test_connection=True,
        no_timestamp=True, name='run', outputs_dir=str(output), read_timeout=2, total_timeout=2,
    )


def qwen_reply() -> dict[str, Any]:
    return {'text': REF, 'finish_reason': 'stop', 'usage': {'prompt_tokens': 1, 'completion_tokens': 1, 'total_tokens': 2}}


def vv_reply(segments: list[dict[str, Any]] | None = None, **kwargs: Any) -> dict[str, Any]:
    return {'choices': [{'finish_reason': 'stop', 'message': {'content': json.dumps(segments or [{
        'Start': 0.0, 'End': 0.04, 'Speaker ID': 0, 'Content': REF,
    }])}}], 'usage': {'prompt_tokens': 0, 'completion_tokens': 1, 'total_tokens': 1}, **kwargs}


async def _local_server(protocol: str = 'qwen'):
    routes = web.RouteTableDef()
    active = 0
    received = []

    @routes.post('/v1/audio/transcriptions')
    @routes.post('/v1/chat/completions')
    async def upload(request: web.Request) -> web.StreamResponse:
        nonlocal active
        active += 1
        try:
            content_type = request.headers.get('Content-Type', '')
            received.append((content_type, await request.json() if content_type.startswith('application/json') else await request.read(), request.headers.get('X-ASR-Prepared')))
            # Delay every exchange until the peer has been dispatched and read the request.
            await asyncio.sleep(0.18)
            if protocol == 'vibevoice':
                return web.json_response(vv_reply([{'Content': REF}]))
            if active == 1:
                return web.Response(status=503)
            reply = qwen_reply()
            reply['text'] = 'Hello word'
            return web.json_response(reply)
        finally:
            active -= 1

    app = web.Application()
    app.add_routes(routes)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, '127.0.0.1', 0)
    await site.start()
    yield f'http://127.0.0.1:{site._server.sockets[0].getsockname()[1]}', received
    await runner.cleanup()


@contextlib.asynccontextmanager
async def _server_context(protocol: str = 'qwen'):
    server = _local_server(protocol)
    url, received = await anext(server)
    try:
        yield url, received
    finally:
        await server.aclose()


def with_server(case, protocol: str = 'qwen'):
    async def run():
        async with _server_context(protocol) as (url, received):
            await case(url, received)

    return run()


def scratch(root: Path, label: str) -> Path:
    path = root / f'{label}-{uuid.uuid4().hex[:8]}'
    path.mkdir()
    return path


def test_default_adapter_is_opt_in_only() -> None:
    assert Arguments(model='chat').api == 'openai'


def test_cli_parses_audio_dataset_without_opening_files(tmp_path: Path) -> None:
    import argparse
    parser = argparse.ArgumentParser()
    add_argument(parser)
    args = parser.parse_args(['--api', 'asr', '--dataset', 'asr_audio', '--model', 'asr-test', '--dataset-path', str(tmp_path / 'not-yet-created.wav'),
                              '--dataset-args', '{"reference":"Hello world"}', '--number', '2', '--parallel', '2'])
    assert args.api == 'asr' and args.dataset == 'asr_audio' and isinstance(args.dataset_args, dict)
    validated = Arguments(**{key: value for key, value in vars(args).items() if value is not None})
    assert validated.number == [2] and validated.parallel == [2]


def test_wav_and_wire_payload_are_frozen(tmp_path: Path) -> None:
    path = wav(tmp_path / 'sentinel.wav')
    original = path.read_bytes()
    args = arguments(path, tmp_path / 'out')
    dataset = ASRAudioDataset(args)
    assert dataset.seconds == pytest.approx(0.04)
    headers, request_id = ASRPlugin(args).extract_body_meta({'model': 'asr-test', 'file': {'buffer': original}}, {'Authorization': 'not-real'})
    assert request_id is None and headers['Authorization'] == 'not-real' and '\n' not in headers['Authorization']
    plugin = ASRPlugin(args)
    body = plugin.build_request(None)
    headers, request_id = plugin.extract_body_meta(body, {})
    assert request_id == body['_asr_id'] and body['_asr_wire']
    assert headers['Content-Type'].startswith('multipart/form-data; boundary=')
    boundary = headers['Content-Type'].split('boundary=')[1].encode('ascii')
    delimiter = b'--' + boundary
    audio_part = body['_asr_wire'].split(delimiter)[3]
    assert body['_asr_wire'].count(delimiter) == 4 and audio_part.split(b'\r\n\r\n', 1)[1].removesuffix(b'\r\n') == original
    assert dataset.digest == hashlib.sha256(original).hexdigest()
    path.write_bytes(original[:-1] + bytes([original[-1] ^ 1]))
    assert body['_asr_wire'].split(delimiter)[3].split(b'\r\n\r\n', 1)[1].removesuffix(b'\r\n') == original
    assert plugin.build_request(None)['_asr_id'] != body['_asr_id']


@pytest.mark.parametrize('mutation', [
    lambda path: path.write_bytes(b'RIFF'),
    lambda path: wav(path, channels=2),
    lambda path: wav(path, width=1),
    lambda path: wav(path, duration_ms=0),
    lambda path: path.write_bytes(path.read_bytes()[:-2]),
    lambda path: path.write_bytes(path.read_bytes().replace(b'fmt ', b'list', 1)),
])
def test_invalid_pcm_is_rejected(tmp_path: Path, mutation: Any) -> None:
    path = wav(tmp_path / 'bad.wav')
    mutation(path)
    with pytest.raises(ValueError, match='WAV|PCM|RIFF'):
        ASRAudioDataset(arguments(path, tmp_path / 'out'))


@pytest.mark.parametrize(('kwargs', 'needle'), [
    ({'warmup_num': 1}, 'warmup'), ({'open_loop': True}, 'closed-loop'),
    ({'prompt': 'some text'}, 'closed-loop'), ({'sla_auto_tune': True}, 'does not support SLA'),
    ({'api': 'openai'}, '--api asr'), ({'dataset_path': None}, 'PCM WAV'),
])
def test_asr_setting_mismatch_is_rejected_before_sending(tmp_path: Path, kwargs: dict[str, Any], needle: str) -> None:
    base = dict(model='test', dataset='asr_audio', api='asr', dataset_path=str(tmp_path / 'unused.wav'),
                dataset_args={'reference': REF}, warmup_num=0)
    base.update(kwargs)
    if base.get('open_loop'):
        base['rate'] = [2.0]
    if base.get('sla_auto_tune'):
        base['sla_params'] = [{'first_chunk_ms': {'threshold': 1000}}]
    with pytest.raises(ValueError, match=needle):
        Arguments(**base)


def test_repeat_reference_density_and_threshold(tmp_path: Path) -> None:
    path = wav(tmp_path / 'repeat.wav')
    args = arguments(path, tmp_path / 'out', dataset_args={'repeat': 2, 'reference': 'hello world hello world'})
    assert ASRAudioDataset(args).audio_seconds == pytest.approx(0.08)
    with pytest.raises(ValueError, match='first pass'):
        ASRAudioArgs(reference='hello world', repeat=2)
    assert ASRAudioArgs(reference='hello! hello!', repeat=2).repeat == 2
    assert ASRAudioArgs(reference='hello world hello world', repeat=2).repeat == 2
    with pytest.raises(ValueError, match='complete passes'):
        ASRAudioArgs(reference='Hello! hello extra', repeat=2)
    with pytest.raises(ValueError, match='first pass'):
        ASRAudioArgs(reference='Hello there', repeat=2)
    with pytest.raises(ValueError):
        ASRAudioArgs(reference=REF, wer_threshold=float('nan'))
    qwen = ASRAudioArgs(reference=REF, wer_threshold=0.0)
    assert inspect_transcript(qwen_reply(), qwen, 0.04)['reference_correct']
    assert not inspect_transcript(qwen_reply() | {'text': 'Hello word'}, qwen, 0.04)['reference_correct']


def test_http_real_attempts_keep_errors_latency_and_wer_separate(tmp_path: Path) -> None:
    async def case(url, captured):
        path = wav(tmp_path / 'measured.wav')
        args = arguments(path, tmp_path / 'profile-one', url=url + '/v1/audio/transcriptions', dataset_args={'wer_threshold': 0.0})
        await _check_real_run(args, path, captured)

    asyncio.run(with_server(case))


async def _check_real_run(args: Arguments, path: Path, captured: list[tuple[str, Any]]) -> None:
    result = await asyncio.wait_for(asyncio.to_thread(run_perf_benchmark, args), 15)
    run_name, outcome = next(iter(result.items()))
    assert run_name == 'parallel_2_number_2'
    summary, percentiles = outcome['metrics'], outcome['percentiles']
    assert summary.total_requests == 2 and summary.succeed_requests == 1 and summary.failed_requests == 1
    assert summary.avg_latency >= 0.18 and summary.reference_correct_requests == 0
    assert summary.wer_of_delivered == pytest.approx(1 / 2) and summary.audio_strict_valid_requests == 0
    assert all(len(row) == 3 and row[2] == 'wav' for row in captured)
    assert summary.reference_correct_requests < summary.quality_evaluated_requests
    assert len(captured) == 2 and len({row[1] for row in captured}) == 1
    assert path.read_bytes() in captured[0][1]
    report = json.loads((Path(args.outputs_dir) / run_name / 'asr_metrics.json').read_text(encoding='utf-8'))
    assert report['requests'] == 2 and report['delivered'] == 1
    assert report['error_counts'] == {'http_503': 1} and report['quality_evaluated'] == 1
    assert report['correct_transcripts'] == 0
    assert len(percentiles.rows) == 11 and all(row.completion_latency >= 180 for row in percentiles.rows)
    saved = json.loads((Path(args.outputs_dir) / run_name / 'benchmark_percentile.json').read_text(encoding='utf-8'))
    assert saved[-1]['Completion latency (ms)'] == pytest.approx(percentiles.rows[-1].completion_latency)
    assert saved[-1]['Response arrival (s)'] >= 0.18
    assert summary.request_throughput == pytest.approx(summary.succeed_requests / summary.time_taken)


def test_chat_roundtrip_accepts_body_but_flags_missing_timestamp_and_speaker(tmp_path: Path) -> None:
    async def case(url, captured):
        args = arguments(wav(tmp_path / 'chat.wav'), tmp_path / 'chat', protocol='vibevoice', url=url + '/v1/chat/completions', number=[1])
        await _check_chat(args, captured)
        assert captured[0][1]['stream'] is False and captured[0][1]['messages'][0]['content'][0]['input_audio']['format'] == 'wav'

    asyncio.run(with_server(case, protocol='vibevoice'))


async def _check_chat(args: Arguments, captured: list[tuple[str, Any]]) -> None:
    result = await asyncio.wait_for(asyncio.to_thread(run_perf_benchmark, args), 15)
    summary = result['parallel_2_number_1']['metrics']
    assert summary.succeed_requests == 1 and summary.timestamp_valid_requests == 0 and summary.body_valid_requests == 1
    assert summary.audio_strict_valid_requests == 0 and summary.wer_of_delivered == 0.0
    assert len(captured) == 1
    message = captured[0][1]['messages'][0]['content'][0]
    audio = base64.b64decode(message['input_audio']['data'])
    assert audio and message['input_audio']['format'] == 'wav'


def test_named_protocol_rejects_bad_streams_and_reference_is_not_status(tmp_path: Path) -> None:
    duration = 0.125
    q = ASRAudioArgs(reference=REF, protocol='qwen')
    v = ASRAudioArgs(reference=REF, protocol='vibevoice')
    base = inspect_transcript(vv_reply(), v, duration)
    assert base['protocol_valid'] and base['reference_correct'] and base['timestamps_valid']
    missing_speaker = inspect_transcript(vv_reply([{'Content': REF, 'Start': 0, 'End': 0.04}]), v, duration)
    assert missing_speaker['body_valid'] and not missing_speaker['protocol_valid']
    missing_timestamp = inspect_transcript(vv_reply([{'Content': REF, 'Speaker ID': 0}]), v, duration)
    assert missing_timestamp['body_valid'] and not missing_timestamp['timestamps_valid'] and not missing_timestamp['protocol_valid']
    for segments in ([{'Content': REF}], [{'Start': 0.0, 'End': 99, 'Content': REF}], [{'Start': 0.04, 'End': 0.0, 'Content': REF}], [{'Start': False, 'End': 0.04, 'Content': REF}]):
        checked = inspect_transcript(vv_reply(segments), v, duration)
        assert checked['body_valid'] and not checked['timestamps_valid'] and not checked['protocol_valid']
    assert inspect_transcript(vv_reply() | {'usage': {}}, v, duration)['body_valid'] and not inspect_transcript(vv_reply() | {'usage': {}}, v, duration)['protocol_valid']
    assert inspect_transcript(qwen_reply() | {'finish_reason': 'eos'}, q, duration)['protocol_valid']
    final = inspect_transcript(qwen_reply() | {'text': 'world'}, q, duration)
    assert final['protocol_valid'] and not final['reference_correct']
    assert final['edit_distance'] == 1 and final['reference_length'] == 2
    assert inspect_transcript({'text': REF}, q, duration)['body_valid'] and not inspect_transcript({'text': REF}, q, duration)['protocol_valid']
    assert inspect_transcript(qwen_reply(), q, 3)['protocol_valid']
    assert not inspect_transcript(qwen_reply() | {'text': ''}, q, duration)['protocol_valid']
    assert inspect_transcript(vv_reply([{'Start': 0.0, 'End': duration, 'Speaker ID': 0, 'Content': REF}]), v, duration)['timestamps_valid']
    assert not inspect_transcript(vv_reply() | {'choices': []}, v, duration)['protocol_valid']
    assert inspect_transcript({'text': REF, 'usage': {'type': 'duration', 'seconds': duration}}, q, duration)['protocol_valid']


def test_preencoded_http_bytes_use_actual_multipart_and_header_override(tmp_path: Path) -> None:
    async def case(url, captured):
        path = wav(tmp_path / 'proxy.wav')
        args = arguments(path, tmp_path / 'proxy', protocol='vibevoice', url=url + '/v1/chat/completions', max_tokens=7)
        plugin = ASRPlugin(args)
        body, probe = plugin.build_request(None), plugin.build_request(None)
        async with AioHttpClient(args, plugin) as client:
            received = await client.post(body, propagate_unexpected_errors=True)
            assert os.fspath(received.request_id).startswith(body['_asr_id'] + ':')
            await client.post(probe, propagate_unexpected_errors=True)
        async with aiohttp.ClientSession() as session:
            for packet in (body, probe):
                async with session.post(args.url, data=packet['_asr_wire'], headers=packet['_asr_headers'], allow_redirects=False) as reply:
                    assert reply.status == 200
                    await reply.read()
        assert all(row[0].startswith('application/json') for row in captured)
        assert len(captured) == 4 and {row[1]['max_tokens'] for row in captured[2:]} == {7}
        assert captured[2][1]['stream'] is False

    asyncio.run(with_server(case, protocol='vibevoice'))


def test_empty_and_failed_samples_do_not_claim_throughput(tmp_path: Path) -> None:
    # All failed attempts plus an end-to-end cancellation are intentionally tested separately.
    from evalscope.perf.utils.benchmark_util import BenchmarkData, BenchmarkMetrics
    data = BenchmarkData(api='asr', request_id='none', success=False, error='http_503', start_time=2.0, completed_time=3.0)
    args = arguments(wav(tmp_path / 'none.wav'), tmp_path / 'none')
    (tmp_path / 'none').mkdir()
    args.__pydantic_private__['_asr_dataset'] = ASRAudioDataset(args)
    attempt = AttemptResult(data, 1.0, False, False, False, None, False, False, None, 0, 'http_503')
    summary, percentiles = __import__('evalscope.perf.plugin.api.asr_report', fromlist=['asr_summary']).asr_summary(
        args, BenchmarkMetrics(total_requests=1, failed_requests=1, asr_attempts=[attempt]), str(tmp_path / 'none')
    )
    assert summary.total_requests == 1 and summary.succeed_requests == 0 and summary.audio_throughput is None
    assert summary.wer_of_delivered is None and not percentiles.rows
    assert not get_percentile_results(str(tmp_path / 'none' / 'benchmark_data.db'), api_type='asr').rows
