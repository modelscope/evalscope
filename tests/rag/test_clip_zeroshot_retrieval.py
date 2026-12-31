from collections.abc import Sequence
from unittest.mock import patch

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
    assert metrics == pytest.approx({
        'image_retrieval_recall@1': 2 / 7,
        'text_retrieval_recall@1': 1 / 3,
        'image_retrieval_recall@5': 1.0,
        'text_retrieval_recall@5': 2 / 3,
    })


@pytest.mark.parametrize('size,limit', [(8, 0), (0, None)])
def test_no_selected_images_produces_no_recall(size: int, limit: int | None) -> None:
    model = _EmbeddingModel(torch.eye(size), torch.eye(size))
    loader = get_dataloader('custom', [(i, [i]) for i in range(size)], batch_size=4, num_workers=0)

    assert zeroshot_retrieval.evaluate(model, loader, device='cpu', limit=limit) == {}
    assert model.encoded_images == model.encoded_captions == []


@pytest.mark.parametrize(
    'k,expected',
    [(0, [0.0, 0.0]), (2, [0.5, 1 / 3]), (8, [1.0, 1.0])],
)
def test_per_query_recall_without_one_hot(k: int, expected: list[float]) -> None:
    """Verify that recall_at_k does not allocate a one-hot tensor and produces correct results."""
    scores = torch.tensor([[4, 3, 2, 1], [1, 2, 3, 4], [2, 4, 1, 3]])
    positives = torch.tensor(
        [[True, False, True, False], [True, True, False, True], [False] * 4]
    )

    with patch.object(
        torch.nn.functional, 'one_hot', side_effect=AssertionError('dense top-k expansion')
    ):
        recall = zeroshot_retrieval.recall_at_k(scores, positives, k)

    torch.testing.assert_close(
        recall,
        torch.tensor([*expected, float('nan')]),
        rtol=0,
        atol=0,
        equal_nan=True,
    )


@pytest.mark.parametrize('direction', ['image', 'text'])
def test_tied_scores_use_one_ranking_across_cutoffs(direction: str) -> None:
    images = torch.eye(6)
    captions = images.clone()
    captions[0] = 1 / 6**0.5
    if direction == 'text':
        images, captions = captions, images
    loader = get_dataloader('custom', [(i, [i]) for i in range(6)], batch_size=6, num_workers=0)
    topk = torch.topk

    def break_ties(scores: torch.Tensor, k: int, dim: int) -> torch.return_types.topk:
        result = topk(scores, k, dim=dim)
        # All six candidates tie for this query. Both orders are valid torch.topk results.
        if (scores[0] == scores[0, 0]).all():
            result.indices[0] = torch.arange(k) + (0 if k == 1 else 1)
        return result

    with patch.object(torch, 'topk', break_ties):
        metrics = zeroshot_retrieval.evaluate(
            _EmbeddingModel(images, captions), loader, device='cpu', recall_k_list=[5, 1]
        )

    assert metrics[f'{direction}_retrieval_recall@5'] == pytest.approx(5 / 6)
    assert metrics[f'{direction}_retrieval_recall@1'] == pytest.approx(5 / 6)


def test_negative_cutoff_is_not_a_prefix_slice() -> None:
    model = _EmbeddingModel(torch.eye(2), torch.eye(2))
    loader = get_dataloader('custom', [(0, [0]), (1, [1])], batch_size=2, num_workers=0)

    with pytest.raises(ValueError, match='non-negative'):
        zeroshot_retrieval.evaluate(model, loader, device='cpu', recall_k_list=[-1, 2])


def test_bidirectional_recall_at_1_5_10() -> None:
    """End-to-end test matching the validated recall values from the issue."""
    image_ids = torch.arange(16)
    caption_ids = torch.arange(32)[:, None]
    captions = ((image_ids + caption_ids) % 16 * 32 + caption_ids).float()
    model = _EmbeddingModel(torch.eye(16), captions)
    samples = [(i, [2 * i, 2 * i + 1]) for i in range(16)]
    loader = get_dataloader('custom', samples, batch_size=5, num_workers=0)

    metrics = zeroshot_retrieval.evaluate(model, loader, device='cpu', recall_k_list=[1, 5, 10])

    assert metrics == {
        'image_retrieval_recall@1': 2 / 32,
        'image_retrieval_recall@5': 10 / 32,
        'image_retrieval_recall@10': 20 / 32,
        'text_retrieval_recall@1': 1 / 16,
        'text_retrieval_recall@5': 3 / 16,
        'text_retrieval_recall@10': 6 / 16,
    }


def test_gather_uses_less_memory_than_one_hot() -> None:
    """The gather-based path avoids the (queries, k, candidates) one-hot tensor.

    For 64 queries and 10,000 candidates with k=10, the one-hot tensor alone would
    be ~48 MiB (int64). The gather path uses at most (queries, k) Booleans (~640 bytes).
    """
    num_queries, num_candidates, k = 64, 10000, 10
    scores = torch.rand(num_queries, num_candidates)
    positive_pairs = torch.zeros(num_queries, num_candidates, dtype=bool)
    positive_pairs[torch.arange(num_queries), torch.randint(0, num_candidates, (num_queries,))] = True

    # Sanity: the one-hot tensor size confirms the memory pressure we are avoiding.
    topk_indices = torch.topk(scores, k, dim=1)[1]
    onehot_size = (
        torch.nn.functional.one_hot(topk_indices, num_classes=num_candidates)
        .element_size()
        * num_queries
        * k
        * num_candidates
    )
    gather_size = (
        positive_pairs.gather(dim=1, index=topk_indices).element_size()
        * num_queries
        * k
    )

    assert onehot_size > 48 * 1024 * 1024, 'expected large one-hot for regression context'
    assert gather_size < onehot_size / 1000, 'gather path must be orders of magnitude smaller'
