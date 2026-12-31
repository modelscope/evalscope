"""Multipart transcription remains an option of the existing openai API."""

import asyncio
import json
from pathlib import Path

import pytest
from aiohttp import web

from evalscope.perf.arguments import Arguments
from evalscope.perf.benchmark import get_requests
from evalscope.perf.core.http_client import AioHttpClient
from evalscope.perf.plugin import ApiRegistry
from evalscope.perf.plugin.api.openai_api import OpenaiPlugin


def options(url, dataset_path=None, **kw):
    defaults = dict(
        api='openai', model='demo', url=url, dataset_path=dataset_path,
        stream=False, number=1, parallel=1, no_test_connection=True,
    )
    return Arguments(**{**defaults, **kw})


def test_chat_and_transcription_routes_are_distinct():
    chat = Arguments(api='openai', model='demo', stream=False, no_test_connection=True)
    alias = options('http://127.0.0.1:8000/v1/audio/transcriptions', api='openai_audio')
    assert not chat._audio_transcription and chat.apply_chat_template is True
    assert chat.url.endswith('/v1/chat/completions')
    assert not OpenaiPlugin(chat)._audio
    a = options('https://example.invalid/proxy/v1/audio/transcriptions')
    assert a._audio_transcription and a.apply_chat_template is False
    assert a.url.endswith('/proxy/v1/audio/transcriptions')
    assert alias.api == 'openai'
    assert alias.url == 'http://127.0.0.1:8000/v1/audio/transcriptions'
    with pytest.raises(ValueError, match='non-streaming'):
        Arguments(api='openai', model='demo', url=a.url, stream=True, no_test_connection=True)
    plugin = OpenaiPlugin(chat)
    body = plugin.build_request(
        [{'role': 'user', 'content': {'type': 'input_audio', 'input_audio': {'data': 'data:audio/wav;base64,UklGRg==', 'format': 'wav'}}}]
    )
    assert body['messages'][0]['content']['input_audio'] == {'data': 'data:audio/wav;base64,UklGRg==', 'format': 'wav'}
    assert body['stream'] is False


def test_openai_audio_dataset_reads_independent_original_files(tmp_path):
    (tmp_path / 'one.wav').write_bytes(b'RIFFaudio-one')
    (tmp_path / 'two.wav').write_bytes(b'RIFFaudio-two')
    (tmp_path / 'm.jsonl').write_text(json.dumps({'file': 'one.wav'}) + '\n' + json.dumps({'audio_file': 'two.wav'}) + '\n')
    a = options('http://127.0.0.1:1/v1/audio/transcriptions', str(tmp_path / 'm.jsonl'), dataset='audio_file', number=2, stream=False)
    a.parallel = 1

    async def collect():
        return [body async for body, _ in get_requests(a, ApiRegistry.get_class(a.api)(a))]

    requests = asyncio.run(collect())
    assert [body['file'] for body in requests] == [str((tmp_path / 'one.wav').resolve()), str((tmp_path / 'two.wav').resolve())]
    assert all(body['model'] == 'demo' and body['stream'] is False for body in requests)
    with pytest.raises(ValueError, match='dataset directory'):
        OpenaiPlugin(a).build_request({'file': '../outside.wav'})
    a.stream = True
    with pytest.raises(ValueError, match='single-shot'):
        OpenaiPlugin(a)


@pytest.mark.parametrize('mode, payload', [
    ('literal', {'text': 'hello'}),
    ('duration', {'text': 'hello', 'usage': {'type': 'duration', 'seconds': 1}}),
    ('tokens', {'text': 'hello', 'usage': {'prompt_tokens': 4, 'completion_tokens': 2}}),
    ('http', b'not ready'),
    ('error', {'error': {'message': 'failed'}}),
    ('nonjson', b'non-json'),
    ('plain', b'{}'),
])
def test_multipart_real_wav_roundtrip_is_framed_without_payload_in_request_log(tmp_path, mode, payload):
    raw = b'RIFF\x28\x00\x00\x00WAVEfmt \x10\x00\x00\x00\x01\x00\x01\x00\x40\x1f\x00\x00\x40\x1f\x00\x00\x01\x00\x08\x00data\x04\x00\x00\x00\x80\x80\x80\x80'
    audio = tmp_path / 'short.wav'
    audio.write_bytes(raw)
    a = options('http://127.0.0.1:1/v1/audio/transcriptions', str(tmp_path / 'm.jsonl'))
    a.parallel = 1
    api = OpenaiPlugin(a)
    request = api.build_request({'file': audio.name, 'filename': 'readable-name.wav', 'language': 'en'})
    assert request['file'] == str(audio.resolve())
    seen = []

    async def roundtrip():
        async def handle(req):
            reader = await req.multipart()
            fields = {}
            while (part := await reader.next()) is not None:
                if part.name == 'file':
                    fields[part.name] = await part.read()
                    fields['filename'] = part.filename
                else:
                    fields[part.name] = await part.text()
            seen.append((fields, req.headers.get('Accept')))
            if mode == 'http':
                return web.Response(status=503, body=payload)
            if mode in ('nonjson', 'plain'):
                return web.Response(body=payload, content_type='application/json' if mode == 'nonjson' else 'text/html')
            return web.Response(body=payload.encode() if isinstance(payload, str) else json.dumps(payload).encode(), content_type='application/json')

        app = web.Application()
        app.router.add_post('/v1/audio/transcriptions', handle)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, '127.0.0.1', 0)
        await site.start()
        a.url = f'http://127.0.0.1:{site._server.sockets[0].getsockname()[1]}/v1/audio/transcriptions'
        try:
            async with AioHttpClient(a, api) as client:
                return await client.post(request)
        finally:
            await runner.cleanup()

    got = asyncio.run(roundtrip())
    if mode == 'tokens':
        assert got.success and got.generated_text == 'hello'
        assert got.response_messages == [payload]
        got.finalize(api)
        assert (got.prompt_tokens, got.completion_tokens) == (4, 2)
    elif mode == 'nonjson':
        assert not got.success and got.error is not None and got.status_code == 200
    elif mode == 'plain':
        assert not got.success and got.error is not None and got.status_code == 200
    else:
        assert got.success == (mode in ('literal', 'duration'))
        assert (got.error is None) == (mode in ('literal', 'duration'))
        if got.success:
            assert got.generated_text == 'hello'
            assert got.response_messages == [payload]
            if mode == 'duration':
                got.finalize(api)
                assert (got.prompt_tokens, got.completion_tokens) == (0, 0)
        if mode == 'http':
            assert got.status_code == 503 and b'not ready' in str(got.error).encode()
    assert got.completed_time >= got.start_time
    fields, accept = seen[0]
    assert fields['file'] == raw and fields['model'] == 'demo' and fields['language'] == 'en'
    assert fields['filename'] == 'readable-name.wav'
    assert json.loads(got.request) == {'model': 'demo', 'audio_bytes': len(raw), 'filename': 'readable-name.wav'}
    assert got.query_latency >= 0


def test_protocol_defaults_and_audio_prompt_field():
    embedding = Arguments(api='openai_embedding', model='demo', no_test_connection=True)
    assert embedding.url == 'http://127.0.0.1:8877/v1/embeddings'
    anthropic = Arguments(api='anthropic', model='demo', no_test_connection=True)
    assert anthropic.url.endswith('/v1/messages')
    audio = Arguments(api='openai_audio', model='demo', stream=False, no_test_connection=True)
    assert audio.api == 'openai' and audio.url.endswith('/v1/audio/transcriptions')
    plugin = OpenaiPlugin(audio)
    body = plugin.build_request({'file': 'sample.wav', 'prompt': 'glossary'})
    assert body['file'].endswith('sample.wav') and body['prompt'] == 'glossary'
