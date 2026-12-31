import base64
import random
from io import BytesIO
from typing import Any

from PIL import Image

from evalscope.api.registry import get_benchmark
from evalscope.config import TaskConfig


def _encode(image: Image.Image, fmt: str) -> bytes:
    buffer = BytesIO()
    image.save(buffer, format=fmt)
    return buffer.getvalue()


def _record(*images: bytes) -> dict[str, Any]:
    return {
        'question_text': 'Which shape is larger?',
        'question_answer': 'Circle',
        'question_id': 'shapes',
        'question_images': [f'image-{i}' for i in range(len(images))],
        'question_images_decoded': [{'bytes': image} for image in images],
        'image_attribution': [],
    }


def test_zerobench_keeps_each_image_mime_type_and_payload() -> None:
    adapter = get_benchmark('zerobench', TaskConfig(datasets=['zerobench']))
    image = Image.new('RGB', (8, 8), color='red')
    jpeg, png = _encode(image, 'JPEG'), _encode(image, 'PNG')
    sample = adapter.record_to_sample(_record(jpeg, png))

    text, first, second = sample.input[0].content
    assert 'Which shape is larger?' in text.text
    for part, fmt, original in [(first, 'jpeg', jpeg), (second, 'png', png)]:
        header, data = part.image.split(',', 1)
        assert header == f'data:image/{fmt};base64'
        assert base64.b64decode(data) == original
    assert adapter.benchmark_meta.max_image_bytes == 10_000_000
    assert adapter.benchmark_meta.evaluation_version == 'v1.1'
    assert sample.target == 'Circle'
    assert sample.metadata['question_id'] == 'shapes'


def test_zerobench_honors_configured_image_limit() -> None:
    config = TaskConfig(datasets=['zerobench'], dataset_args={'zerobench': {'max_image_bytes': '64kb'}})
    adapter = get_benchmark('zerobench', config)
    noise = Image.frombytes('RGB', (512, 512), random.Random(42).randbytes(512 * 512 * 3))
    original = _encode(noise, 'PNG')
    assert len(original) > 64 * 1024

    sample = adapter.record_to_sample(_record(original))
    header, data = sample.input[0].content[1].image.split(',', 1)
    compressed = base64.b64decode(data)
    assert len(compressed) <= 64 * 1024
    assert header == 'data:image/jpeg;base64'
    with Image.open(BytesIO(compressed)) as image:
        image.load()
        assert image.format == 'JPEG'
