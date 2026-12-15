"""Exercise the real random-VL generator under both protocol defaults."""

from pathlib import Path

import numpy as np
import pytest
from tokenizers import Tokenizer, decoders, models
from transformers import PreTrainedTokenizerFast

from evalscope.perf.arguments import Arguments
from evalscope.perf.plugin.registry import ApiRegistry, DatasetRegistry


@pytest.mark.parametrize(('api', 'wraps_chat'), [('anthropic', False), ('openai', True)])
def test_random_vl_preserves_generated_prompt(tmp_path: Path, api: str, wraps_chat: bool) -> None:
    backend = Tokenizer(models.BPE({char: idx for idx, char in enumerate('abcdefghijklmnop')}, []))
    backend.decoder = decoders.Fuse()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, clean_up_tokenization_spaces=False)
    tokenizer.chat_template = "{{ 'a' + messages[0]['content'] + 'b' }}"
    tokenizer.save_pretrained(tmp_path)
    args = Arguments(
        api=api,
        model='stub',
        dataset='random_vl',
        tokenizer_path=str(tmp_path),
        parallel=1,
        number=1,
        min_prompt_length=8,
        max_prompt_length=8,
        prefix_length=0,
        seed=5,
        image_width=8,
        image_height=8,
    )
    assert args.apply_chat_template is wraps_chat

    state = np.random.get_state()
    try:
        np.random.seed(5)
        expected = next(DatasetRegistry.get_class('random')(args).build_messages())
        np.random.seed(5)
        messages = next(DatasetRegistry.get_class('random_vl')(args).build_messages())
    finally:
        np.random.set_state(state)
    prompt = expected[0]['content'] if wraps_chat else expected
    body = ApiRegistry.get_class(api)(args).build_request(messages)
    text, image = body['messages'][0]['content']

    assert len(tokenizer.encode(text['text'], add_special_tokens=False)) == (6 if wraps_chat else 8)
    assert text == {'type': 'text', 'text': prompt}
    assert image['type'] == ('image' if api == 'anthropic' else 'image_url')
