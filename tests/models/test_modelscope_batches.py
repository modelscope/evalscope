from concurrent.futures import ThreadPoolExecutor
from queue import Queue
from threading import Event, Thread
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from evalscope.api.messages import ChatMessageUser
from evalscope.api.model import GenerateConfig
from evalscope.models import modelscope as modelscope_module
from tests.models.test_modelscope_usage import _make_api


class _TestTokenizer:
    chat_template = None

    def __call__(self, inputs: list[str], **kwargs: Any) -> dict:
        return {
            'input_ids': torch.ones((len(inputs), 1), dtype=torch.long),
            'attention_mask': torch.ones((len(inputs), 1), dtype=torch.long),
        }

    def batch_decode(self, sequences: torch.Tensor, **kwargs: Any) -> list[str]:
        return [str(sequence.item()) for sequence in sequences]


class _TestModel:
    device = 'cpu'

    def __init__(self, token: int) -> None:
        self.token = token
        self.calls = []

    def generate(self, input_ids: torch.Tensor, num_return_sequences: int = 1, **kwargs: Any) -> SimpleNamespace:
        self.calls.append((len(input_ids), num_return_sequences))
        prompts = input_ids.repeat_interleave(num_return_sequences, dim=0)
        completions = torch.full((len(prompts), 1), self.token)
        return SimpleNamespace(sequences=torch.cat((prompts, completions), dim=1), logits=None)


def test_generate_batches_only_compatible_local_requests(monkeypatch: Any) -> None:
    all_queued = Event()
    queued = [Event() for _ in range(4)]

    class GatedQueue(Queue):
        def put(self, item, *args, **kwargs):
            super().put(item, *args, **kwargs)
            queued[self.qsize() - 1].set()

        def get(self, block=True, timeout=None):
            assert all_queued.wait(timeout=5)
            return super().get(block, timeout=0.05 if timeout is not None else None)

    monkeypatch.setattr(modelscope_module, 'batch_queue', GatedQueue())
    monkeypatch.setattr(modelscope_module, 'batch_thread', None)
    api_a = _make_api()
    api_a.model = _TestModel(10)
    api_a.tokenizer = _TestTokenizer()
    api_b = _make_api()
    api_b.model = _TestModel(20)
    api_b.tokenizer = _TestTokenizer()
    requests = [(api_a, 1), (api_b, 1), (api_b, 1), (api_b, 2)]

    with ThreadPoolExecutor(max_workers=4) as pool:
        replies = []
        try:
            for (api, n), submitted in zip(requests, queued):
                reply = pool.submit(
                    api.generate,
                    [ChatMessageUser(content='hello')],
                    [],
                    'none',
                    GenerateConfig(batch_size=4, do_sample=True, n=n),
                )
                replies.append(reply)
                assert submitted.wait(timeout=5)
        finally:
            all_queued.set()
        choices = [[choice.message.text for choice in reply.result(timeout=5).choices] for reply in replies]

    assert choices == [['10'], ['20'], ['20'], ['20', '20']]
    assert api_a.model.calls == [(1, 1)]
    assert api_b.model.calls == [(2, 1), (1, 2)]


def test_generation_recovers_after_batch_worker_start_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    workers: list[Thread] = []

    class FirstWorker(Thread):
        def start(self) -> None:
            raise RuntimeError('could not start batch worker')

    def create_worker(**kwargs: Any) -> Thread:
        worker = (FirstWorker if not workers else Thread)(**kwargs)
        workers.append(worker)
        return worker

    class CheckedQueue(Queue):
        def put(self, item, *args, **kwargs):
            # Fail promptly if the caller would otherwise wait on the dead worker.
            assert len(workers) == 2 and workers[1].is_alive()
            super().put(item, *args, **kwargs)

    monkeypatch.setattr(modelscope_module, 'Thread', create_worker)
    monkeypatch.setattr(modelscope_module, 'batch_queue', CheckedQueue())
    monkeypatch.setattr(modelscope_module, 'batch_thread', None)
    api = _make_api()
    api.model = _TestModel(10)
    api.tokenizer = _TestTokenizer()
    inputs = [ChatMessageUser(content='hello')]
    config = GenerateConfig(batch_size=1)

    with pytest.raises(RuntimeError, match='could not start batch worker'):
        api.generate(inputs, [], 'none', config)

    assert api.generate(inputs, [], 'none', config).completion == '10'
    assert modelscope_module.batch_thread is workers[1]
