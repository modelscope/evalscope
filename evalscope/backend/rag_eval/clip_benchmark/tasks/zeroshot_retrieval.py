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
        recall@k k's to use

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
        if any(not group for group in batch_texts):
            raise ValueError('Each selected retrieval image must have a non-empty caption group')

        # store the index of image for each text
        batch_texts_image_index = [ind for ind, texts in zip(inds, batch_texts) for text in texts]

        # compute the embedding of images and texts
        batch_images_emb = model.encode_image(batch_images)
        batch_texts_emb = model.encode_text(batch_texts)

        batch_images_emb_list.append(batch_images_emb.cpu())
        batch_texts_emb_list.append(batch_texts_emb.cpu())
        texts_image_index.extend(batch_texts_image_index)

    if not batch_images_emb_list:
        return {}

    batch_size = len(batch_images_emb_list[0])

    # concatenate all embeddings
    images_emb = torch.cat(batch_images_emb_list)
    texts_emb = torch.cat(batch_texts_emb_list)

    # get the score for each text and image pair
    scores = texts_emb @ images_emb.t()

    # construct a the positive pair matrix, which tells whether each text-image pair is a positive or not
    positive_pairs = torch.zeros_like(scores, dtype=bool)
    positive_pairs[torch.arange(len(scores)), texts_image_index] = True
    metrics = {}
    for recall_k in recall_k_list:
        # Note that recall_at_k computes **actual** recall i.e. nb_true_positive/nb_positives, where the number
        # of true positives, e.g. for text retrieval, is, for each image,  the number of retrieved texts matching that image among the top-k.
        # Also, the number of positives are the total number of texts matching the image in the dataset, as we have a set of captions
        # for each image, that number will be greater than 1 for text retrieval.
        # However, image/text retrieval recall@k, the way it is done in CLIP-like papers, is a bit different.
        # recall@k, in CLIP-like papers, is, for each image, either 1 or 0. It is 1 if atleast one text matches the image among the top-k.
        # so we can easily compute that using the actual recall, by checking whether there is at least one true positive,
        # which would be the case if the recall is greater than 0. One we compute the recal for each image (or text), we average
        # it over the dataset.
        metrics[f'image_retrieval_recall@{recall_k}'] = (
            (batchify(recall_at_k, scores, positive_pairs, batch_size, device, k=recall_k) > 0).float().mean().item()
        )
        metrics[f'text_retrieval_recall@{recall_k}'] = (
            (
                batchify(
                    recall_at_k,
                    scores.T,
                    positive_pairs.T,
                    batch_size,
                    device,
                    k=recall_k,
                )
                > 0
            )
            .float()
            .mean()
            .item()
        )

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
        if len(images) != len(captions):
            raise ValueError(f'Expected one caption group per image, got {len(captions)} for {len(images)} images')
        yield images, captions, torch.arange(start, end)
        if end == limit:
            return
        start = end


def recall_at_k(scores: torch.Tensor, positive_pairs: torch.Tensor, k: int) -> torch.Tensor:
    """
    Compute the recall at k for each sample
    :param scores: similarity scores between query and candidate embeddings
    :param k: maximum number of candidates to retrieve per query
    :param positive_pairs: boolean matrix of relevant candidates for each query
    :return: fraction of each query's relevant candidates found in its top k
    """
    num_queries, num_candidates = scores.shape
    topk_indices = torch.topk(scores, min(k, num_candidates), dim=1)[1]
    nb_positive = positive_pairs.sum(dim=1)
    topk_indices_onehot = torch.nn.functional.one_hot(topk_indices, num_classes=num_candidates)
    positive_pairs_reshaped = positive_pairs.view(num_queries, 1, num_candidates)
    # a true positive means a positive among the topk
    nb_true_positive = (topk_indices_onehot * positive_pairs_reshaped).sum(dim=(1, 2))
    # compute recall at k
    recall_at_k = nb_true_positive / nb_positive
    return recall_at_k


def batchify(func, X, Y, batch_size, device, *args, **kwargs):
    results = []
    for start in range(0, len(X), batch_size):
        end = start + batch_size
        x = X[start:end].to(device)
        y = Y[start:end].to(device)
        result = func(x, y, *args, **kwargs).cpu()
        results.append(result)
    return torch.cat(results)
