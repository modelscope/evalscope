from collections.abc import Iterable, Iterator, Sequence
from typing import Any

import torch
from tqdm import tqdm

from evalscope.utils.logger import get_logger

logger = get_logger()


def evaluate(
    model: Any,
    dataloader: Iterable,
    device: str | torch.device,
    amp: bool = True,
    recall_k_list: Sequence[int] = (5,),
    limit: int | None = None,
) -> dict[str, float]:
    """
    Evaluate the model on the given dataset

    Parameters
    ----------

    model: torch.nn.Module
        CLIP-like model with `encode_image` and `encode_text`

    dataloader: torch.utils.data.Dataloader
        dataloader to use for evaluation

    device: cpu/cuda

    amp: whether to use automatic mixed precision

    recall_k_list: list of int
        Recall cutoffs, evaluated as prefixes of one ranking per query.

    limit: int
        maximum number of images to evaluate, including all captions for each selected image

    Returns
    -------

    dict of retrieval metrics, or an empty dict if no images are selected
    """
    # list of batch of images embedding
    batch_images_emb_list = []
    # list of batch of text embedding
    batch_texts_emb_list = []
    # for each text, we collect the corresponding image index, as each image can have multiple corresponding texts
    texts_image_index = []
    for batch_images, batch_texts, inds in tqdm(dataloader_with_indices(dataloader, limit)):

        # store the index of image for each text
        batch_texts_image_index = [ind for ind, texts in zip(inds, batch_texts) for text in texts]

        # compute the embedding of images and texts
        batch_images_emb = model.encode_image(batch_images)
        batch_texts_emb = model.encode_text(batch_texts)

        batch_images_emb_list.append(batch_images_emb.cpu())
        batch_texts_emb_list.append(batch_texts_emb.cpu())
        texts_image_index.extend(batch_texts_image_index)

    if not batch_images_emb_list or len(recall_k_list) == 0:
        return {}
    if min(recall_k_list) < 0:
        raise ValueError('Recall cutoffs must be non-negative')

    batch_size = len(batch_images_emb_list[0])

    # concatenate all embeddings
    images_emb = torch.cat(batch_images_emb_list)
    texts_emb = torch.cat(batch_texts_emb_list)

    # get the score for each text and image pair
    scores = texts_emb @ images_emb.t()

    # construct a the positive pair matrix, which tells whether each text-image pair is a positive or not
    positive_pairs = torch.zeros_like(scores, dtype=bool)
    positive_pairs[torch.arange(len(scores)), texts_image_index] = True

    max_k = max(recall_k_list)

    def hits_at_cutoffs(batch_scores: torch.Tensor, positives: torch.Tensor) -> torch.Tensor:
        # Separate topk calls can break ties differently. CLIP counts any relevant item in each prefix as a hit.
        matches = _topk_matches(batch_scores, positives, max_k)
        return torch.stack([matches[:, :k].any(dim=1) for k in recall_k_list], dim=1)

    image_recall = batchify(hits_at_cutoffs, scores, positive_pairs, batch_size, device).float().mean(dim=0)
    text_recall = batchify(hits_at_cutoffs, scores.T, positive_pairs.T, batch_size, device).float().mean(dim=0)
    metrics = {}
    for i, k in enumerate(recall_k_list):
        metrics[f'image_retrieval_recall@{k}'] = image_recall[i].item()
        metrics[f'text_retrieval_recall@{k}'] = text_recall[i].item()

    return metrics


def dataloader_with_indices(dataloader: Iterable, limit: int | None = None) -> Iterator[tuple]:
    """Yield at most `limit` images with their caption groups and global image indices."""
    if limit is not None and limit <= 0:
        return
    start = 0
    for images, captions in dataloader:
        end = start + len(images)
        if limit is not None and end > limit:
            remaining = limit - start
            images = images[:remaining]
            captions = captions[:remaining]
            end = limit
        yield images, captions, torch.arange(start, end)
        if end == limit:
            return
        start = end


def _topk_matches(scores: torch.Tensor, positive_pairs: torch.Tensor, k: int) -> torch.Tensor:
    indices = torch.topk(scores, min(k, scores.shape[1]), dim=1).indices
    # Gather only the ranked candidates to avoid a (queries, k, candidates) one-hot tensor.
    return positive_pairs.gather(dim=1, index=indices)


def recall_at_k(scores: torch.Tensor, positive_pairs: torch.Tensor, k: int) -> torch.Tensor:
    """
    Compute the recall at k for each sample
    :param scores: similarity scores between query and candidate embeddings
    :param k: maximum number of candidates to retrieve per query
    :param positive_pairs: boolean matrix of relevant candidates for each query
    :return: fraction of each query's relevant candidates found in its top k
    """
    return _topk_matches(scores, positive_pairs, k).sum(dim=1) / positive_pairs.sum(dim=1)


def batchify(func, X, Y, batch_size, device, *args, **kwargs):
    results = []
    for start in range(0, len(X), batch_size):
        end = start + batch_size
        x = X[start:end].to(device)
        y = Y[start:end].to(device)
        result = func(x, y, *args, **kwargs).cpu()
        results.append(result)
    return torch.cat(results)
