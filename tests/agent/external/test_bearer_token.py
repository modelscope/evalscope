import asyncio
from types import SimpleNamespace
from typing import Any, Iterator
from unittest.mock import AsyncMock

import aiohttp
import pytest

from evalscope.agent.external.bridge import ModelProxyServer
from evalscope.agent.external.bridge.server import _BridgeAuthError, _extract_bearer_token
from evalscope.utils.asyncio_runtime import AsyncioLoopRunner


@pytest.fixture(autouse=True)
def _clear_bridge_runner() -> Iterator[None]:
    yield
    AsyncioLoopRunner.shutdown_for_thread()


def _request(headers: dict[str, str]) -> Any:
    return SimpleNamespace(headers=headers)


@pytest.mark.parametrize('value', ['Bearer ', 'Bearer   ', 'bearer', 'bearer\t'])
def test_empty_bearer_token_does_not_raise(value: str) -> None:
    assert _extract_bearer_token(_request({'Authorization': value})) is None


@pytest.mark.parametrize('value', ['Bearer trial-abc', 'bearer\ttrial-abc', 'BEARER  trial-abc  '])
def test_bearer_token_is_extracted_with_whitespace_tolerance(value: str) -> None:
    assert _extract_bearer_token(_request({'Authorization': value})) == 'trial-abc'


def test_empty_bearer_token_falls_back_to_api_key_headers() -> None:
    assert _extract_bearer_token(_request({'Authorization': 'Bearer ', 'x-api-key': 'trial-abc'})) == 'trial-abc'
    assert _extract_bearer_token(_request({'Authorization': 'Bearer ', 'x-goog-api-key': 'trial-xyz'})) == 'trial-xyz'


def test_lookup_session_rejects_empty_bearer_token_with_auth_error() -> None:
    async def run() -> None:
        proxy = ModelProxyServer('127.0.0.1', None, asyncio.get_running_loop())
        with pytest.raises(_BridgeAuthError):
            await proxy._lookup_session(_request({'Authorization': 'Bearer '}))

    asyncio.run(run())


def test_anthropic_messages_rejects_empty_bearer_token_with_401() -> None:
    async def run() -> None:
        proxy = await ModelProxyServer.get_or_start()
        try:
            async with aiohttp.ClientSession() as client:
                async with client.post(
                    f'{proxy.base_url}/anthropic/v1/messages',
                    headers={'Authorization': 'Bearer '},
                    json={'model': 'test-model', 'messages': [{'role': 'user', 'content': 'test'}]},
                ) as response:
                    assert response.status == 401
                    payload = await response.json()
                    assert payload['error']['type'] == 'authentication_error'
        finally:
            await proxy.shutdown()

    asyncio.run(run())


def test_trial_ready_accepts_bearer_token_separated_by_tab() -> None:
    model = SimpleNamespace(name='test-model', generate_async=AsyncMock())

    async def run() -> None:
        proxy = await ModelProxyServer.get_or_start()
        try:
            async with proxy.trial_session(model=model, framework='test') as session, aiohttp.ClientSession() as client:
                async with client.get(
                    f'{proxy.base_url}/trial-ready',
                    headers={'Authorization': f'Bearer\t{session.token}'},
                ) as response:
                    assert response.status == 200
        finally:
            await proxy.shutdown()

    asyncio.run(run())
