import pytest

pytest.importorskip('torch')
pytest.importorskip('modelscope')

from evalscope.models import modelscope


def test_batch_worker_start_can_retry_after_initial_failure(monkeypatch):
    started = []

    class Worker:

        def __init__(self, *, target, daemon):
            assert target is modelscope.process_batches
            assert daemon is True

        def start(self):
            started.append(self)
            if len(started) == 1:
                raise RuntimeError('could not start worker')

    class Queue:
        def put(self, item):
            assert len(started) == 2, 'request enqueued without a live worker'
            item.future.set_result(['complete'])

    monkeypatch.setattr(modelscope, 'Thread', Worker)
    monkeypatch.setattr(modelscope, 'batch_thread', None)
    monkeypatch.setattr(modelscope, 'batch_queue', Queue())

    request = modelscope.GenerateInput(
        input='test', device='cpu', tokenizer=None, generator=None, decoder=None, batch_size=1
    )
    with pytest.raises(RuntimeError, match='could not start worker'):
        modelscope.batched_generate(request)
    assert modelscope.batched_generate(request) == ['complete']
    assert modelscope.batched_generate(request) == ['complete']
    assert started == [started[0], modelscope.batch_thread]
