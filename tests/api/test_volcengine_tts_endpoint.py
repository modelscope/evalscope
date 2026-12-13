from io import BytesIO
from typing import Any

import pytest
import requests

from evalscope.api.model import get_model
from evalscope.constants import EvalType


@pytest.mark.parametrize(
    ('base_url', 'expected'),
    [
        (None, 'https://openspeech.bytedance.com/api/v3/tts/unidirectional'),
        ('https://tts.test/api/v3/tts/', 'https://tts.test/api/v3/tts/unidirectional'),
        ('https://tts.test/api/v3/tts/unidirectional', 'https://tts.test/api/v3/tts/unidirectional'),
        ('https://tts.test/api/v3/tts/unidirectional/sse/', 'https://tts.test/api/v3/tts/unidirectional/sse'),
    ],
    ids=['default', 'base-url', 'chunked-endpoint', 'sse-endpoint'],
)
def test_volcengine_preserves_explicit_stream_endpoint(
    monkeypatch: pytest.MonkeyPatch, base_url: str | None, expected: str
) -> None:
    def post(session: requests.Session, url: str, **kwargs: Any) -> requests.Response:
        assert url == expected
        response = requests.Response()
        response.status_code = 200
        response.raw = BytesIO(b'{"code":0,"data":"YXVkaW8="}\n{"code":20000000,"data":null}')
        return response

    monkeypatch.setattr('requests.Session.post', post)
    model = get_model(
        model='seed-tts-2.0',
        eval_type=EvalType.TEXT2SPEECH,
        base_url=base_url,
        api_key='test-key',
        model_args={'speaker': 'test-speaker'},
        memoize=False,
    )
    model.generate('Hello there.')
