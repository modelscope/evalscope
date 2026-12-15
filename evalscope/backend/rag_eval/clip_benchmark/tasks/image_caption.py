import os
from collections.abc import Iterable
from typing import Any

import pandas as pd
from tqdm import tqdm

from evalscope.backend.rag_eval.clip_benchmark.tasks.zeroshot_retrieval import dataloader_with_indices
from evalscope.backend.rag_eval.utils.tools import save_to_jsonl, save_to_tsv
from evalscope.utils.logger import get_logger

logger = get_logger()


def evaluate(model: Any, dataloader: Iterable, limit: int | None = None, output_path: str = '') -> dict[str, Any]:
    """
    Convert captioned images and reference descriptions into a retrieval dataset.
    Parameters
    ----------
    model: MultiModalModel
        model to caption the image
    dataloader: torch.utils.data.Dataloader
    limit: int
        Maximum number of images to caption, keeping all descriptions for each retained image.
    Returns
    -------
    Conversion status and retrieval data path.
    """
    query_caption_index = []
    total_captions = []
    total_querys = []
    for batch_images, batch_texts, inds in tqdm(dataloader_with_indices(dataloader, limit)):
        captions = model.encode_image(batch_images)
        querys = [text for texts in batch_texts for text in texts]

        batch_texts_image_index = [ind for ind, texts in zip(inds.tolist(), batch_texts) for text in texts]

        total_captions.extend(captions)
        total_querys.extend(querys)
        query_caption_index.extend(batch_texts_image_index)

    write_file(total_querys, total_captions, query_caption_index, output_path)
    return {'convertion_successful': True, 'save_path': output_path}


def write_file(query_list, corpus_list, qrels_list, output_path):
    # 处理 query_list
    query_df = pd.DataFrame(query_list, columns=['text'])
    query_df['_id'] = query_df.index
    query_df = query_df[['_id', 'text']]
    save_to_jsonl(query_df, os.path.join(output_path, 'queries.jsonl'))

    # 处理 corpus_list
    corpus_df = pd.DataFrame(corpus_list, columns=['text'])
    corpus_df['_id'] = corpus_df.index
    corpus_df = corpus_df[['_id', 'text']]
    save_to_jsonl(corpus_df, os.path.join(output_path, 'corpus.jsonl'))

    # 处理 qrels_list
    qrels_df = pd.DataFrame(qrels_list, columns=['corpus-id'])
    qrels_df['query-id'] = qrels_df.index
    qrels_df['score'] = 1
    qrels_df = qrels_df[['query-id', 'corpus-id', 'score']]
    save_to_tsv(qrels_df, os.path.join(output_path, 'qrels', 'test.tsv'))

    logger.info('Write files to {}'.format(output_path))
    return
