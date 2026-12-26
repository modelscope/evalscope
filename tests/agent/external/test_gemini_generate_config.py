import pytest

from evalscope.agent.external.bridge.translate_gemini import build_gemini_generate_config


@pytest.mark.parametrize('key', ['generationConfig', 'generation_config'])
@pytest.mark.parametrize(
    ('params', 'expected'),
    [
        ({'topP': 0.0}, 0.0),
        ({'top_p': 0.0}, 0.0),
        ({'topP': 0.7}, 0.7),
        ({'topP': 0.0, 'top_p': 0.7}, 0.0),
        ({'topP': None, 'top_p': 0.7}, 0.7),
        ({}, None),
    ],
)
def test_gemini_top_p(key: str, params: dict, expected: float | None) -> None:
    config = build_gemini_generate_config({key: params})
    assert config.top_p == expected
