from collections.abc import Sequence

import pytest

torch = pytest.importorskip('torch')
pytest.importorskip('sklearn')
pytest.importorskip('langchain_core')

from evalscope.backend.rag_eval.clip_benchmark.dataset_builder import get_dataloader  # noqa: E402
from evalscope.backend.rag_eval.clip_benchmark.tasks import zeroshot_retrieval  # noqa: E402


class _EmbeddingModel:
    def __init__(self, images: torch.Tensor, captions: torch.Tensor) -> None:
        self.images = images
        self.captions = captions
        self.encoded_images: list[int] = []
        self.encoded_captions: list[int] = []

    def encode_image(self, images: Sequence[int]) -> torch.Tensor:
        self.encoded_images.extend(images)
        return self.images[list(images)]

    def encode_text(self, groups: Sequence[list[int]]) -> torch.Tensor:
        captions = [caption for group in groups for caption in group]
        self.encoded_captions.extend(captions)
        return self.captions[captions]


@pytest.mark.parametrize(
    'batch_size,limit,count,recall',
    [(3, 6, 6, 1.0), (4, 6, 6, 1.0), (8, 6, 6, 1.0), (8, 3, 3, 1.0), (3, None, 8, 0.75), (3, 20, 8, 0.75)],
)
def test_image_limit_controls_both_retrieval_galleries(
    batch_size: int, limit: int | None, count: int, recall: float
) -> None:
    images = torch.eye(8)
    captions = images.clone()
    # Only the first six image-caption pairs match in the top five.
    captions[6:] = torch.tensor([0.8, 0.7, 0.6, 0.5, 0.4, 0.3, -0.4, -0.5])
    model = _EmbeddingModel(images, torch.nn.functional.normalize(captions))
    loader = get_dataloader('custom', [(i, [i]) for i in range(8)], batch_size, num_workers=0)

    metrics = zeroshot_retrieval.evaluate(model, loader, device='cpu', limit=limit)

    assert metrics == {'image_retrieval_recall@5': recall, 'text_retrieval_recall@5': recall}
    assert model.encoded_images == model.encoded_captions == list(range(count))


def test_recall_caps_k_separately_for_images_and_captions() -> None:
    # Image 0's caption ranks fourth, and both of image 2's captions rank below fifth.
    captions = [[2, 0, 1]] + [[3, 0, 1]] * 3 + [[0, 2, 1]] + [[0, 1, -1]] * 2 + [[0, 0, 1]]
    model = _EmbeddingModel(torch.eye(3)[[0, 1, 2, 0]], torch.nn.functional.normalize(torch.tensor(captions).float()))
    samples = [(0, [0]), (1, [1, 2, 3, 4]), (2, [5, 6]), (3, [7])]
    loader = get_dataloader('custom', samples, batch_size=2, num_workers=0)

    metrics = zeroshot_retrieval.evaluate(model, loader, device='cpu', recall_k_list=[1, 5], limit=3)

    assert model.encoded_images == [0, 1, 2]
    assert model.encoded_captions == list(range(7))
    assert metrics == pytest.approx(
        {
            'image_retrieval_recall@1': 2 / 7,
            'text_retrieval_recall@1': 1 / 3,
            'image_retrieval_recall@5': 1.0,
            'text_retrieval_recall@5': 2 / 3,
        }
    )


@pytest.mark.parametrize('size,limit', [(8, 0), (0, None)])
def test_no_selected_images_produces_no_recall(size: int, limit: int | None) -> None:
    model = _EmbeddingModel(torch.eye(size), torch.eye(size))
    loader = get_dataloader('custom', [(i, [i]) for i in range(size)], batch_size=4, num_workers=0)

    assert zeroshot_retrieval.evaluate(model, loader, device='cpu', limit=limit) == {}
    assert model.encoded_images == model.encoded_captions == []


@pytest.mark.parametrize('groups', [[[0]], [[0], [1], [1]], [[0], []]])
def test_retrieval_rejects_missing_or_unmatched_caption_groups(groups):
    model = _EmbeddingModel(torch.eye(2), torch.eye(2))

    with pytest.raises(ValueError, match='caption group'):
        zeroshot_retrieval.evaluate(model, [([0, 1], groups)], device='cpu')

    assert model.encoded_images == model.encoded_captions == []


def test_retrieval_checks_only_selected_caption_groups():
    model = _EmbeddingModel(torch.eye(2), torch.eye(2))

    metrics = zeroshot_retrieval.evaluate(model, [([0, 1], [[0], []])], device='cpu', limit=1)

    assert metrics == {'image_retrieval_recall@5': 1.0, 'text_retrieval_recall@5': 1.0}
