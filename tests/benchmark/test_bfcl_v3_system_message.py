"""BFCL-v3 function calling runs must keep a question's own system message, as the official FC handlers do."""

import importlib
import json
from typing import Any, Dict, List

import pytest

from evalscope.api.registry import get_benchmark
from evalscope.config import TaskConfig

FUNCTIONS = "[{'name': 'get_movies', 'parameters': {'type': 'dict', 'required': ['city']}}]"
PROMPT = f'You are an expert in function composition.\nHere is a list of functions in JSON format:\n{FUNCTIONS}\n'
OWN_MESSAGE = '\nYou help users find movies.\n\n\nDefault the movie date to Nov, 4, 2024.\n'
USER = {'role': 'user', 'content': 'which movies are playing today in Noida?'}


def _sent_turns(monkeypatch: pytest.MonkeyPatch, system: str, is_fc_model: bool) -> List[List[Dict[str, Any]]]:
    module = importlib.import_module('evalscope.benchmarks.bfcl.v3.bfcl_v3_adapter')
    monkeypatch.setattr(module, 'check_import', lambda *args, **kwargs: True)
    dataset_args = {'bfcl_v3': {'extra_params': {'is_fc_model': is_fc_model}}}
    adapter = get_benchmark('bfcl_v3', TaskConfig(model='mock', datasets=['bfcl_v3'], dataset_args=dataset_args))
    record = {
        'subset': 'live_multiple',
        'multi_turn': False,
        'functions': '[]',
        'tools': '[]',
        'missed_functions': '{}',
        'initial_config': '{}',
        'turns': json.dumps([[{'role': 'system', 'content': system}, USER]]),
    }
    return adapter.record_to_sample(record).metadata['turns']


def test_fc_model_keeps_own_system_message(monkeypatch: pytest.MonkeyPatch) -> None:
    # The dataset stores the prompt-mode system prompt and the question's own message in one string.
    turns = _sent_turns(monkeypatch, f'{PROMPT}\n\n{OWN_MESSAGE}', is_fc_model=True)
    assert turns == [[{'role': 'system', 'content': OWN_MESSAGE}, USER]]


def test_fc_model_drops_function_list_prompt(monkeypatch: pytest.MonkeyPatch) -> None:
    assert _sent_turns(monkeypatch, PROMPT, is_fc_model=True) == [[USER]]


def test_prompt_mode_is_unchanged(monkeypatch: pytest.MonkeyPatch) -> None:
    system = f'{PROMPT}\n\n{OWN_MESSAGE}'
    assert _sent_turns(monkeypatch, system, is_fc_model=False) == [[{'role': 'system', 'content': system}, USER]]
