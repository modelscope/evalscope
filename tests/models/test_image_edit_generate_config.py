from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from PIL import Image

from evalscope.api.messages import ChatMessageUser, ContentImage, ContentText
from evalscope.api.model import GenerateConfig
from evalscope.models.image_edit_model import ImageEditAPI
from evalscope.utils.io_utils import PIL_to_base64
from tests.models.test_image_model_output import _install_fake_pipeline


@pytest.mark.parametrize(
    'image_options',
    [{}, {'height': 640, 'width': 960, 'guidance_scale': 0.0}],
)
def test_image_edit_passes_requested_generation_options(
    monkeypatch: pytest.MonkeyPatch, image_options: dict[str, int | float]
) -> None:
    image = Image.new('RGB', (8, 8), color='blue')
    _install_fake_pipeline(monkeypatch, 'QwenImageEditPipeline', image)
    api = ImageEditAPI(model_name='Qwen-Image-Edit-test')
    pipeline = Mock(return_value=SimpleNamespace(images=[image]))
    api.model = pipeline
    input_image = PIL_to_base64(image, format='PNG', add_header=True)

    api.generate(
        input=[ChatMessageUser(content=[ContentText(text='make it green'), ContentImage(image=input_image)])],
        tools=[],
        tool_choice='none',
        config=GenerateConfig(num_inference_steps=5, negative_prompt='red', **image_options),
    )

    arguments = pipeline.call_args.kwargs
    assert arguments.pop('image').size == (8, 8)
    assert arguments == {
        'prompt': 'make it green',
        'num_inference_steps': 5,
        'negative_prompt': 'red',
        **image_options,
    }
