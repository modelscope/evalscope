import base64
from pathlib import Path

import pytest
import requests

from evalscope.utils.uri_utils import data_uri_mime_type, file_as_data, file_as_data_uri, is_data_uri, is_http_url


@pytest.mark.parametrize('scheme', ['http', 'https', 'HTTP', 'HTTPS', 'hTtP', 'hTtPs'])
def test_http_media_preserves_original_url(scheme: str, monkeypatch: pytest.MonkeyPatch) -> None:
    url = f'{scheme}://example.test/Images/Photo.PNG?key=MiXeD'
    payload = b'image bytes'
    calls: list[tuple[str, int]] = []

    def get(source: str, *, timeout: int) -> requests.Response:
        calls.append((source, timeout))
        response = requests.Response()
        response.status_code = 200
        response._content = payload
        return response

    monkeypatch.setattr(requests, 'get', get)

    assert file_as_data(url) == (payload, 'image/png')
    encoded = base64.b64encode(payload).decode('ascii')
    assert file_as_data_uri(url) == f'data:image/png;base64,{encoded}'
    assert calls == [(url, 30), (url, 30)]


@pytest.mark.parametrize(
    'content_type, expected',
    [
        ('image/jpeg', 'image/jpeg'),
        ('audio/ogg; codecs=opus', 'audio/ogg'),
        ('application/octet-stream', 'image/png'),
        ('image/not a type', 'image/png'),
        ('', 'image/png'),
    ],
)
def test_extensionless_http_media_type(content_type: str, expected: str, monkeypatch: pytest.MonkeyPatch) -> None:
    response = requests.Response()
    response.status_code = 200
    response._content = b'media'
    if content_type:
        response.headers['Content-Type'] = content_type
    monkeypatch.setattr(requests, 'get', lambda *args, **kwargs: response)

    assert file_as_data_uri('https://example.test/media/123') == f'data:{expected};base64,bWVkaWE='


@pytest.mark.parametrize('source', ['image.png', '/tmp/image.png', 'file:///tmp/image.png', 'ftp://example.test/image.png'])
def test_non_http_sources_are_not_http_urls(source: str) -> None:
    assert not is_http_url(source)


def test_local_file_and_data_uri_do_not_make_requests(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    payload = b'local image bytes'
    path = tmp_path / 'image.png'
    path.write_bytes(payload)
    encoded = base64.b64encode(payload).decode('ascii')
    data_uri = f'data:image/png;base64,{encoded}'

    def unexpected_request(*args: object, **kwargs: object) -> None:
        pytest.fail('Local files and data URIs must not make HTTP requests')

    monkeypatch.setattr(requests, 'get', unexpected_request)

    assert file_as_data(str(path)) == (payload, 'image/png')
    assert file_as_data(data_uri) == (payload, 'image/png')
    assert file_as_data_uri(str(path)) == data_uri
    assert file_as_data_uri(data_uri) == data_uri


@pytest.mark.parametrize(
    'uri, mime_type',
    [
        ('data:audio/L16;rate=16000;base64,AAA=', 'audio/L16'),
        ('data:text/plain;charset=utf-8;base64,AAA=', 'text/plain'),
        ('data:audio/L16;rate=16000;channels=1;base64,AAA=', 'audio/L16'),
    ],
)
def test_data_uri_with_media_type_parameters_is_decoded(uri: str, mime_type: str) -> None:
    assert is_data_uri(uri)
    assert data_uri_mime_type(uri) == mime_type
    assert file_as_data(uri) == (bytes(2), mime_type)


@pytest.mark.parametrize('uri', ['data:text/plain,hello', 'data:audio/L16;rate=16000,AAA=', 'notdata:a/b;base64,AAA='])
def test_non_base64_data_uris_are_not_base64_data_uris(uri: str) -> None:
    assert not is_data_uri(uri)
