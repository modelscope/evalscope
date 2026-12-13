import base64
import json
from io import BytesIO
from typing import Any

import pytest
import requests

from evalscope.api.model import get_model
from evalscope.constants import EvalType
from evalscope.utils.uri_utils import data_uri_to_base64


@pytest.mark.parametrize('use_sse', [False, True], ids=['chunked', 'sse'])
@pytest.mark.parametrize('completed', [False, True], ids=['truncated', 'completed'])
def test_volcengine_tts_requires_synthesis_completion(
    monkeypatch: pytest.MonkeyPatch, use_sse: bool, completed: bool
) -> None:
    events = [
        (352, {'code': 0, 'data': base64.b64encode(chunk).decode('ascii')})
        for chunk in (b'first audio piece', b'second audio piece')
    ]
    if completed:
        events.append((152, {'code': 20000000, 'data': None, 'usage': {'text_words': 2}}))

    def post(*args: Any, **kwargs: Any) -> requests.Response:
        response = requests.Response()
        response.status_code = 200
        if use_sse:
            response.headers['Content-Type'] = 'text/event-stream'
            body = ''.join(f'event: {event}\ndata: {json.dumps(payload)}\n\n' for event, payload in events)
        else:
            body = '\n'.join(json.dumps(payload) for _, payload in events)
        response.raw = BytesIO(body.encode('utf-8'))
        return response

    monkeypatch.setattr('requests.Session.post', post)
    model = get_model(
        model='seed-tts-2.0',
        eval_type=EvalType.TEXT2SPEECH,
        base_url='https://tts.test/api/v3/tts/unidirectional',
        api_key='test-key',
        model_args={'speaker': 'test-speaker'},
        memoize=False,
    )
    if completed:
        output = model.generate('Hello there.')
        audio = output.message.content[0].audio
        assert base64.b64decode(data_uri_to_base64(audio)) == b'first audio piecesecond audio piece'
        assert output.metadata['usage'] == {'text_words': 2}
    else:
        with pytest.raises(RuntimeError, match='ended before synthesis completed'):
            model.generate('Hello there.')
