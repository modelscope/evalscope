"""Sample-failure logs keep the provider HTTP status, error body and request id."""
from typing import Any, Dict, Optional

import httpx
import openai
import pytest

from evalscope.evaluator.evaluator import _format_exception_detail


def _bad_request(*, body: Dict[str, Any], headers: Optional[Dict[str, str]] = None) -> openai.BadRequestError:
    response = httpx.Response(
        400,
        headers=headers or {},
        request=httpx.Request('POST', 'https://example.test/v1/chat/completions'),
    )
    return openai.BadRequestError('Error code: 400 - unknown error', response=response, body=body)


def test_exception_detail_includes_status_error_body_and_request_id() -> None:
    exc = _bad_request(
        body={
            'error': {'message': 'unknown error', 'type': 'Internal Server Error'},
            'request_id': 'rid-body',
            'type': 'error',
        },
        headers={'x-request-id': 'rid-header'},
    )

    detail = _format_exception_detail(exc)

    assert detail == (
        ' [status=400 body={"message": "unknown error", "type": "Internal Server Error"} request_id=rid-header]'
    )


def test_exception_detail_reads_request_id_from_body_without_header() -> None:
    exc = _bad_request(
        body={
            'error': {'message': 'unknown error', 'type': 'Internal Server Error'},
            'request_id': 'rid-body',
        },
    )

    detail = _format_exception_detail(exc)

    assert 'request_id=rid-body' in detail


def test_exception_detail_truncates_large_body() -> None:
    exc = _bad_request(body={'error': {'message': 'x' * 1000, 'type': 'Internal Server Error'}})

    detail = _format_exception_detail(exc)

    assert detail.startswith(' [status=400 body=')
    assert len(detail) < 600


def _sdk_bad_request(*, headers: Optional[Dict[str, str]] = None) -> openai.BadRequestError:
    """Raise a 400 through the real OpenAI client and its HTTP transport."""
    envelope = {
        'error': {'message': 'unknown error', 'type': 'Internal Server Error'},
        'request_id': 'rid-body',
        'type': 'error',
    }

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(400, headers=headers or {}, json=envelope)

    client = openai.OpenAI(
        api_key='test-key',
        base_url='https://example.test/v1',
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    with pytest.raises(openai.BadRequestError) as caught:
        client.chat.completions.create(model='test-model', messages=[{'role': 'user', 'content': 'hi'}])
    return caught.value


def test_sdk_unwrapped_body_still_logs_top_level_request_id() -> None:
    """Newer SDKs set exc.body to body['error']; request_id stays in response.json()."""
    exc = _sdk_bad_request()

    assert exc.body == {'message': 'unknown error', 'type': 'Internal Server Error'}
    detail = _format_exception_detail(exc)

    assert detail == (
        ' [status=400 body={"message": "unknown error", "type": "Internal Server Error"} request_id=rid-body]'
    )


def test_sdk_error_prefers_request_id_header_over_envelope() -> None:
    exc = _sdk_bad_request(headers={'x-request-id': 'rid-header'})

    detail = _format_exception_detail(exc)

    assert 'request_id=rid-header' in detail
    assert 'request_id=rid-body' not in detail


def test_exception_detail_is_empty_for_plain_exceptions() -> None:
    assert _format_exception_detail(ValueError('boom')) == ''
