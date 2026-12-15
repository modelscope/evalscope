import base64
import random
from io import BytesIO
from typing import Any

import pytest
from PIL import Image

from evalscope.api.messages import ContentImage, ContentText
from evalscope.api.registry import get_benchmark
from evalscope.config import TaskConfig


def _image_bytes(image_format: str, noisy: bool = False) -> bytes:
    image = (
        Image.frombytes('RGB', (768, 768), random.Random(42).randbytes(768 * 768 * 3))
        if noisy
        else Image.new('RGB', (4, 4), color='red')
    )
    buffer = BytesIO()
    image.save(buffer, format=image_format)
    return buffer.getvalue()


def _record(images_list: Any) -> dict[str, Any]:
    return {
        'question': 'What organelle is stained in the micrograph?',
        'choices': ['Mitochondria', 'Golgi apparatus', 'Nucleus', 'Lysosome'],
        'correct_index': 0,
        'images_list': images_list,
    }


def _adapter(**dataset_args: Any):
    config = TaskConfig(
        datasets=['micro_vqa'],
        dataset_args={'micro_vqa': dataset_args},
    )
    return get_benchmark('micro_vqa', config)


def test_micro_vqa_applies_max_image_bytes_limit() -> None:
    adapter = _adapter(max_image_bytes=65536)
    oversized_png = _image_bytes('PNG', noisy=True)
    small_png = _image_bytes('PNG', noisy=False)
    assert len(oversized_png) > 65536

    sample = adapter.record_to_sample(_record([{'bytes': oversized_png}, {'bytes': small_png}]))
    content = sample.input[0].content
    assert [type(part) for part in content] == [ContentText, ContentImage, ContentImage]

    compressed_uri = content[1].image
    compressed_bytes = base64.b64decode(compressed_uri.split(',', 1)[1])
    assert len(compressed_bytes) <= 65536
    assert compressed_uri.startswith('data:image/jpeg;base64,')
    with Image.open(BytesIO(compressed_bytes)) as img:
        img.load()
        assert img.format == 'JPEG'

    small_uri = content[2].image
    assert small_uri.startswith('data:image/png;base64,')
    assert base64.b64decode(small_uri.split(',', 1)[1]) == small_png


@pytest.mark.parametrize('image_format', ['JPEG', 'PNG'])
@pytest.mark.parametrize('limit', [None, 65536])
def test_micro_vqa_preserves_embedded_image_mime_type(image_format: str, limit: int | None) -> None:
    adapter = _adapter(max_image_bytes=limit)
    data = _image_bytes(image_format)
    sample = adapter.record_to_sample(_record([{'bytes': data, 'path': '/missing/stale.png'}]))

    content = sample.input[0].content
    assert [type(part) for part in content] == [ContentText, ContentImage]
    uri = content[1].image
    assert uri.startswith(f'data:image/{image_format.lower()};base64,')
    assert base64.b64decode(uri.split(',', 1)[1]) == data
    assert sample.target == 'A'


@pytest.mark.parametrize('images_list', [None, []])
def test_micro_vqa_handles_missing_or_empty_images_list(images_list: Any) -> None:
    adapter = _adapter()
    sample = adapter.record_to_sample(_record(images_list))
    assert [type(part) for part in sample.input[0].content] == [ContentText]
    assert adapter.benchmark_meta.evaluation_version == 'v1.1'
