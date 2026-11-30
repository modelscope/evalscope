import base64
from pathlib import Path

import pytest

from evalscope.api.messages import ChatMessageUser, ContentImage


@pytest.mark.parametrize('scheme', ['http', 'https', 'HTTP', 'HTTPS', 'hTtP', 'hTtPs'])
def test_image_urls_are_sent_as_url_sources(scheme: str) -> None:
    pytest.importorskip('anthropic')
    from evalscope.models.utils.anthropic import anthropic_chat_messages

    url = f'{scheme}://example.com/image.png?version=1'
    _, messages = anthropic_chat_messages(
        [ChatMessageUser(content=[ContentImage(image=url, internal={'anthropic': {'cache_control': {'type': 'ephemeral'}}})])]
    )

    assert messages[0]['content'] == [
        {'type': 'image', 'source': {'type': 'url', 'url': url}, 'cache_control': {'type': 'ephemeral'}}
    ]


@pytest.mark.parametrize('source_kind', ['path', 'data_uri'])
def test_local_images_remain_base64_sources(source_kind: str, tmp_path: Path) -> None:
    pytest.importorskip('anthropic')
    from evalscope.models.utils.anthropic import anthropic_chat_messages

    image_data = base64.b64decode(
        'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+jRZkAAAAASUVORK5CYII='
    )
    encoded = base64.b64encode(image_data).decode('ascii')
    if source_kind == 'path':
        image_path = tmp_path / 'image.png'
        image_path.write_bytes(image_data)
        source = str(image_path)
    else:
        source = f'data:image/png;base64,{encoded}'

    _, messages = anthropic_chat_messages([ChatMessageUser(content=[ContentImage(image=source)])])

    assert messages[0]['content'] == [
        {'type': 'image', 'source': {'type': 'base64', 'media_type': 'image/png', 'data': encoded}}
    ]


def _image_bytes(image_format: str) -> bytes:
    from io import BytesIO

    from PIL import Image

    buffer = BytesIO()
    Image.new('RGB', (2, 2), 'red').save(buffer, format=image_format)
    return buffer.getvalue()


@pytest.mark.parametrize(
    ('declared', 'image_format', 'expected'),
    [
        ('image/png', 'JPEG', 'image/jpeg'),  # CMMU and others label JPEG bytes as PNG
        ('image/jpg', 'PNG', 'image/png'),  # MathVista and MathVision send the invalid image/jpg
        ('image/JPEG', 'JPEG', 'image/jpeg'),  # RefCOCO keeps PIL's upper-case format name
        ('image/png', 'GIF', 'image/gif'),
        ('image/png', 'PNG', 'image/png'),
    ],
)
def test_base64_media_type_follows_the_image_bytes(declared: str, image_format: str, expected: str) -> None:
    pytest.importorskip('anthropic')
    from evalscope.models.utils.anthropic import anthropic_chat_messages

    encoded = base64.b64encode(_image_bytes(image_format)).decode('ascii')
    _, messages = anthropic_chat_messages(
        [ChatMessageUser(content=[ContentImage(image=f'data:{declared};base64,{encoded}')])]
    )

    assert messages[0]['content'][0]['source'] == {'type': 'base64', 'media_type': expected, 'data': encoded}


@pytest.mark.parametrize('data', ['<base64-data-removed>', base64.b64encode(b'not an image').decode('ascii')])
def test_undetected_bytes_keep_the_declared_media_type(data: str) -> None:
    pytest.importorskip('anthropic')
    from evalscope.models.utils.anthropic import anthropic_chat_messages

    _, messages = anthropic_chat_messages([ChatMessageUser(content=[ContentImage(image=f'data:image/webp;base64,{data}')])])

    assert messages[0]['content'][0]['source']['media_type'] == 'image/webp'
