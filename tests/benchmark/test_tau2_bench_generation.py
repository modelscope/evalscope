import importlib
import sys
import types
from dataclasses import dataclass
from typing import Any, Dict, List, Optional
from unittest.mock import MagicMock, patch

from evalscope.api.model.model_output import ChatCompletionChoice, ModelOutput, ModelUsage


@dataclass
class _StubAssistantMessage:
    role: str
    content: Optional[str] = None
    tool_calls: Optional[List[Any]] = None
    cost: Optional[float] = None
    usage: Optional[Dict[str, Any]] = None
    raw_data: Optional[Dict[str, Any]] = None


@dataclass
class _StubToolCall:
    id: str
    name: str
    arguments: Dict[str, Any]


def _make_tau2_stubs() -> Dict[str, types.ModuleType]:
    tau2 = types.ModuleType('tau2')
    tau2_utils = types.ModuleType('tau2.utils')
    tau2_llm_utils = types.ModuleType('tau2.utils.llm_utils')
    tau2_llm_utils.generate = lambda *args, **kwargs: None
    tau2_llm_utils.to_litellm_messages = lambda msgs: [{'role': 'user', 'content': 'hi'}]

    tau2_data_model = types.ModuleType('tau2.data_model')
    tau2_message = types.ModuleType('tau2.data_model.message')
    tau2_message.AssistantMessage = _StubAssistantMessage
    tau2_message.Message = Any
    tau2_message.ToolCall = _StubToolCall

    tau2_tasks = types.ModuleType('tau2.data_model.tasks')
    tau2_tasks.Task = MagicMock()

    tau2_env = types.ModuleType('tau2.environment')
    tau2_tool = types.ModuleType('tau2.environment.tool')
    tau2_tool.Tool = Any

    tau2_run = types.ModuleType('tau2.run')
    tau2_run.run_task = MagicMock()

    return {
        'tau2': tau2,
        'tau2.utils': tau2_utils,
        'tau2.utils.llm_utils': tau2_llm_utils,
        'tau2.data_model': tau2_data_model,
        'tau2.data_model.message': tau2_message,
        'tau2.data_model.tasks': tau2_tasks,
        'tau2.environment': tau2_env,
        'tau2.environment.tool': tau2_tool,
        'tau2.run': tau2_run,
    }


def _load_tau2_generation():
    mod_name = 'evalscope.benchmarks.tau_bench.tau2_bench.generation'
    sys.modules.pop(mod_name, None)
    return importlib.import_module(mod_name)


def test_patched_generate_handles_none_usage():
    completion = ModelOutput(
        model='test-model',
        choices=[ChatCompletionChoice.from_content('hello')],
        usage=None,
    )
    mock_model = MagicMock()
    mock_model.generate.return_value = completion

    with patch.dict(sys.modules, _make_tau2_stubs()):
        gen = _load_tau2_generation()
        with patch.dict(gen.MODEL_DICT, {'agent': mock_model}):
            result = gen.patched_generate(model='agent', messages=[])

    assert result.role == 'assistant'
    assert result.content == 'hello'
    assert result.usage is None


def test_patched_generate_serializes_present_usage():
    completion = ModelOutput(
        model='test-model',
        choices=[ChatCompletionChoice.from_content('hello')],
        usage=ModelUsage(input_tokens=10, output_tokens=5, total_tokens=15),
    )
    mock_model = MagicMock()
    mock_model.generate.return_value = completion

    with patch.dict(sys.modules, _make_tau2_stubs()):
        gen = _load_tau2_generation()
        with patch.dict(gen.MODEL_DICT, {'agent': mock_model}):
            result = gen.patched_generate(model='agent', messages=[])

    assert result.role == 'assistant'
    assert result.content == 'hello'
    assert result.usage == {'input_tokens': 10, 'output_tokens': 5, 'total_tokens': 15}
