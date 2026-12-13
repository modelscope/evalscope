from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from PIL import Image

from evalscope.api.messages import ChatMessageUser, ContentImage, ContentText
from evalscope.api.model import get_model_with_task_config
from evalscope.config import TaskConfig
from evalscope.constants import EvalType, ModelTask
from evalscope.utils.io_utils import PIL_to_base64
from tests.models.test_image_model_output import _install_fake_pipeline


@pytest.mark.parametrize(
    'generation_options',
    [
        {},
        {'height': 640, 'width': 960, 'guidance_scale': 0.0, 'num_inference_steps': 5, 'negative_prompt': 'red'},
        {'num_inference_steps': 5, 'negative_prompt': 'red'},
    ],
    ids=['defaults', 'explicit-size-and-guidance', 'steps-and-extra-only'],
)
def test_image_edit_passes_requested_generation_options(monkeypatch: pytest.MonkeyPatch, generation_options: dict) -> None:
    image = Image.new('RGB', (8, 8), color='blue')
    _install_fake_pipeline(monkeypatch, 'QwenImageEditPipeline', image)
    monkeypatch.setattr('evalscope.models.model_apis.check_import', lambda *args, **kwargs: None)
    model = get_model_with_task_config(
        TaskConfig(
            model='Qwen-Image-Edit-test',
            model_task=ModelTask.IMAGE_GENERATION,
            eval_type=EvalType.IMAGE_EDITING,
            generation_config=generation_options,
        )
    )
    pipeline = Mock(return_value=SimpleNamespace(images=[image]))
    monkeypatch.setattr(model.api, 'model', pipeline)
    input_image = PIL_to_base64(image, format='PNG', add_header=True)

    model.generate([ChatMessageUser(content=[ContentText(text='make it green'), ContentImage(image=input_image)])])

    arguments = pipeline.call_args.kwargs
    assert arguments.pop('image').size == (8, 8)
    expected = generation_options or {'num_inference_steps': 50}
    assert arguments == {'prompt': 'make it green', **expected}
