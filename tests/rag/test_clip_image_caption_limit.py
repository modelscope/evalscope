import csv
import json
from collections.abc import Sequence
from pathlib import Path

import pytest

pytest.importorskip('torch')
pytest.importorskip('sklearn')
pytest.importorskip('langchain_core')

from evalscope.backend.rag_eval.clip_benchmark.dataset_builder import get_dataloader
from evalscope.backend.rag_eval.clip_benchmark.tasks import image_caption


class _CaptionModel:
    def __init__(self) -> None:
        self.encoded_images: list[int] = []

    def encode_image(self, images: Sequence[int]) -> list[str]:
        self.encoded_images.extend(images)
        return [f'caption {image}' for image in images]


@pytest.mark.parametrize(('limit', 'count'), [(3, 3), (0, 0), (None, 5), (6, 5)])
def test_caption_limit_keeps_corpus_queries_and_qrels_aligned(tmp_path: Path, limit: int | None, count: int) -> None:
    model = _CaptionModel()
    samples = [(i, [f'query {i}a', f'query {i}b']) for i in range(5)]
    loader = get_dataloader('custom', samples, batch_size=2, num_workers=0)

    image_caption.evaluate(model, loader, limit=limit, output_path=str(tmp_path))

    assert model.encoded_images == list(range(count))
    corpus = [json.loads(line) for line in (tmp_path / 'corpus.jsonl').read_text().splitlines() if line.strip()]
    queries = [json.loads(line) for line in (tmp_path / 'queries.jsonl').read_text().splitlines() if line.strip()]
    with (tmp_path / 'qrels' / 'test.tsv').open(newline='') as f:
        qrels = list(csv.DictReader(f, delimiter='\t'))

    assert corpus == [{'_id': i, 'text': f'caption {i}'} for i in range(count)]
    assert queries == [
        {'_id': index, 'text': f'query {i}{suffix}'}
        for index, (i, suffix) in enumerate((i, suffix) for i in range(count) for suffix in ('a', 'b'))
    ]
    assert qrels == [{'query-id': str(i), 'corpus-id': str(i // 2), 'score': '1'} for i in range(2 * count)]
