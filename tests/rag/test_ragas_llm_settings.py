import asyncio
import json
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread
from typing import Any

import pytest
from pydantic import BaseModel


class Answer(BaseModel):
    answer: str


@pytest.fixture
def endpoint(monkeypatch: pytest.MonkeyPatch) -> Iterator[tuple[str, list[dict[str, Any]]]]:
    monkeypatch.setenv('NO_PROXY', '127.0.0.1')
    requests = []

    class Handler(BaseHTTPRequestHandler):

        def do_POST(self) -> None:
            if self.path != '/v1/chat/completions':
                self.send_error(404)
                return
            request = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            requests.append(request)
            answer = Answer(answer='mock answer').model_dump_json()
            message = {'role': 'assistant', 'content': answer}
            finish_reason = 'stop'
            if request.get('tools'):
                message['content'] = None
                message['tool_calls'] = [{
                    'id': 'call_mock',
                    'type': 'function',
                    'function': {'name': request['tools'][0]['function']['name'], 'arguments': answer},
                }]
                finish_reason = 'tool_calls'

            body = json.dumps({
                'id': 'mock-completion',
                'object': 'chat.completion',
                'created': 1,
                'model': request['model'],
                'choices': [
                    {'index': index, 'message': message, 'finish_reason': finish_reason}
                    for index in range(request.get('n', 1))
                ],
                'usage': {'prompt_tokens': 1, 'completion_tokens': 1, 'total_tokens': 2},
            }).encode()
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    with ThreadingHTTPServer(('127.0.0.1', 0), Handler) as server:
        worker = Thread(target=server.serve_forever, kwargs={'poll_interval': 0.05}, daemon=True)
        worker.start()
        try:
            yield f'http://127.0.0.1:{server.server_port}/v1', requests
        finally:
            server.shutdown()
            worker.join()


@pytest.mark.parametrize('fallback', [False, True], ids=['native', 'langchain'])
@pytest.mark.parametrize(
    ('settings', 'expected_temperature', 'expected_tokens'),
    [
        pytest.param({'temperature': 0.73, 'max_tokens': 91}, 0.73, 91, id='configured'),
        pytest.param({}, 0.0, None, id='default'),
        pytest.param({'temperature': 0.0, 'max_tokens': 91}, 0.0, 91, id='explicit-zero'),
    ],
)
def test_ragas_llm_settings(
    endpoint: tuple[str, list[dict[str, Any]]],
    monkeypatch: pytest.MonkeyPatch,
    fallback: bool,
    settings: dict[str, float | int],
    expected_temperature: float,
    expected_tokens: int | None,
) -> None:
    pytest.importorskip('ragas')
    from ragas import _analytics, llms
    from ragas.llms.base import LangchainLLMWrapper
    from ragas.prompt import PydanticPrompt, StringIO

    from evalscope.backend.rag_eval.ragas.arguments import RAGASLLMConfig
    from evalscope.backend.rag_eval.ragas.task_template import _build_llm

    monkeypatch.setattr(_analytics, 'do_not_track', lambda: True)

    class AnswerPrompt(PydanticPrompt[StringIO, Answer]):
        input_model = StringIO
        output_model = Answer
        instruction = 'Return an answer.'

    def unavailable(*args: Any, **kwargs: Any) -> None:
        raise ImportError('Force the LangChain fallback')

    if fallback:
        monkeypatch.setattr(llms, 'llm_factory', unavailable)

    url, requests = endpoint
    config = RAGASLLMConfig(model_name='gpt-4o-mini', api_base=url, api_key='dummy', **settings)
    llm = _build_llm(config)
    prompt = AnswerPrompt()
    data = StringIO(text='test')
    assert asyncio.run(prompt.generate(llm=llm, data=data)).answer == 'mock answer'

    request, = requests
    if not fallback and expected_tokens is None:
        expected_tokens = 1024  # RAGAS supplies its own native default.
    token_limits = {key: request[key] for key in ('max_tokens', 'max_completion_tokens') if key in request}
    assert (request.get('temperature'), list(token_limits.values())) == (
        expected_temperature, [] if expected_tokens is None else [expected_tokens]
    )

    if fallback:
        expected_multi_temperature = expected_temperature
        if 'temperature' not in settings:
            expected_multi_temperature = LangchainLLMWrapper.get_temperature(llm, n=3)
        answers = asyncio.run(prompt.generate_multiple(llm=llm, data=data, n=3))
        assert answers == [Answer(answer='mock answer')] * 3
        assert len(requests) == 2
        assert (requests[-1]['n'], requests[-1]['temperature']) == (3, expected_multi_temperature)

    if fallback and expected_temperature == 0.73:
        answers = asyncio.run(prompt.generate_multiple(llm=llm, data=data, n=3, temperature=0.0))
        assert answers == [Answer(answer='mock answer')] * 3
        assert len(requests) == 3
        assert requests[-1]['temperature'] == 0.0
        assert {key: requests[-1][key] for key in token_limits} == token_limits


def test_testset_generator_forwards_llm_config(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip('ragas')
    from evalscope.backend.rag_eval.ragas.arguments import RAGASLLMConfig
    from evalscope.backend.rag_eval.ragas.tasks import testset_generation

    config = RAGASLLMConfig(model_name='gpt-4o-mini', temperature=0.0, max_tokens=91)
    llm = object()

    def build_llm(llm_config: RAGASLLMConfig) -> object:
        assert llm_config is config
        return llm

    monkeypatch.setattr(testset_generation, '_build_llm', build_llm)
    assert testset_generation._build_ragas_llm(config) is llm


@pytest.mark.parametrize('max_tokens', [91, None], ids=['configured', 'unset'])
def test_testset_answers_honor_token_limit(
    endpoint: tuple[str, list[dict[str, Any]]],
    max_tokens: int | None,
) -> None:
    pytest.importorskip('ragas')
    import pandas as pd

    from evalscope.backend.rag_eval.ragas.arguments import RAGASLLMConfig
    from evalscope.backend.rag_eval.ragas.tasks.testset_generation import _generate_answers

    url, requests = endpoint
    config = RAGASLLMConfig(
        model_name='gpt-4o-mini', api_base=url, api_key='dummy', temperature=0.73, max_tokens=max_tokens
    )
    testset = pd.DataFrame([{'user_input': 'What is the answer?', 'reference_contexts': ['A context.']}])

    answers = _generate_answers(testset, config, 'english')

    assert json.loads(answers.loc[0, 'response']) == {'answer': 'mock answer'}
    request, = requests
    assert request['temperature'] == 0.73
    token_limits = [request[key] for key in ('max_tokens', 'max_completion_tokens') if key in request]
    assert token_limits == ([] if max_tokens is None else [max_tokens])
