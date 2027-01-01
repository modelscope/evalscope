"""Unit tests for the MIA-Bench adapter's image data-URI MIME handling."""
from typing import Any, Dict

from evalscope.api.registry import get_benchmark
from evalscope.config import TaskConfig

# Minimal byte prefixes recognised by filetype.guess_mime.
WEBP_BYTES = b'RIFF' + (12).to_bytes(4, 'little') + b'WEBPVP8 '
JPEG_BYTES = b'\xff\xd8\xff\xe0\x00\x10JFIF\x00'


def _adapter():
    return get_benchmark('mia_bench', TaskConfig(model='mock', datasets=['mia_bench']))


def _record(image_bytes: bytes) -> Dict[str, Any]:
    return {
        'image': {'bytes': image_bytes},
        'instruction': 'describe',
        'components': ['describe'],
        'component_weight': [1],
        'component_type': ['describe'],
    }


def test_record_to_sample_keeps_webp_mime() -> None:
    """The dataset mixes JPEG and WebP images, so the data-URI header must be sniffed."""
    sample = _adapter().record_to_sample(_record(WEBP_BYTES))
    assert sample.input[0].content[0].image.startswith('data:image/webp;base64,')


def test_record_to_sample_keeps_jpeg_mime() -> None:
    """A real JPEG image must still be labelled as image/jpeg."""
    sample = _adapter().record_to_sample(_record(JPEG_BYTES))
    assert sample.input[0].content[0].image.startswith('data:image/jpeg;base64,')
