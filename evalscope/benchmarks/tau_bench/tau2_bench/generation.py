import json
from typing import TYPE_CHECKING, Any, List, Optional

from tau2.data_model.message import AssistantMessage, Message, ToolCall
from tau2.data_model.tasks import Task
from tau2.environment.tool import Tool
from tau2.run import run_task
from tau2.utils.llm_utils import to_litellm_messages

from evalscope.api.dataset.dataset import Sample
from evalscope.api.evaluator import InferenceResult
from evalscope.api.messages.chat_message import dict_to_chat_message
from evalscope.api.model.model import Model
from evalscope.api.model.model_output import ChatCompletionChoice, ModelOutput
from evalscope.api.tool.tool_info import ToolInfo
from evalscope.models.utils.openai import openai_chat_choices

from .._tau2_routing import use_tau_models

if TYPE_CHECKING:
    from .tau2_bench_adapter import Tau2BenchAdapter


def _generate(
    agent: Model,
    user: Model,
    /,
    model: str,
    messages: List[Message],
    tools: Optional[List[Tool]] = None,
    tool_choice: Optional[Any] = None,
    **kwargs: Any,
) -> AssistantMessage:
    oa_model = {'agent': agent, 'user': user}.get(model)
    assert oa_model is not None, f'Unknown Tau2 model: {model}'

    oa_messages = to_litellm_messages(messages)
    tools = [tool.openai_schema for tool in tools] if tools else None
    if tools and tool_choice is None:
        tool_choice = 'auto'

    # Perform request
    completion = oa_model.generate(
        input=[dict_to_chat_message(msg) for msg in oa_messages],
        tools=[ToolInfo.model_validate(tool['function']) for tool in tools] if tools else None,
        tool_choice=tool_choice,
    )

    oa_choices = openai_chat_choices(completion.choices, include_reasoning=False)
    choice = oa_choices[0]
    msg = choice.message

    tool_calls = msg.tool_calls or []
    tool_calls = [
        ToolCall(
            id=tool_call.id,
            name=tool_call.function.name,
            arguments=json.loads(tool_call.function.arguments),
        )
        for tool_call in tool_calls
    ]
    tool_calls = tool_calls or None
    usage = completion.usage.model_dump(exclude_none=True)

    raw_data = completion.model_dump()
    # Stash assistant-level perf_metrics so predict() can reattach it after
    # tau2 strips evalscope-specific fields during its own message conversions.
    perf = completion.message.perf_metrics
    if perf is not None:
        raw_data['_perf_metrics'] = perf.model_dump()

    return AssistantMessage(
        role='assistant',
        content=msg.content,
        tool_calls=tool_calls,
        cost=None,
        usage=usage,
        raw_data=raw_data,
    )


def predict(model: Model, sample: Sample, adapter_instance: 'Tau2BenchAdapter') -> InferenceResult:
    """Run one episode with the requested agent and user models."""
    domain = sample.subset_key
    task = Task.model_validate(sample.metadata)
    with use_tau_models(model, adapter_instance, _generate):
        res = run_task(
            domain=domain,
            task=task,
            agent='llm_agent',
            user='user_simulator',
            llm_agent='agent',
            llm_user='user',
        )

    sample.metadata['task_result'] = res.reward_info.model_dump()

    from evalscope.api.messages.chat_message import ChatMessageAssistant
    from evalscope.api.messages.perf_metrics import PerformanceMetrics

    raw_msgs = res.messages or []
    li_msgs = to_litellm_messages(raw_msgs)
    agent_messages = []
    for raw, li in zip(raw_msgs, li_msgs):
        try:
            chat_msg = dict_to_chat_message(li)
        except Exception:
            continue
        if isinstance(chat_msg, ChatMessageAssistant) and isinstance(raw, AssistantMessage):
            perf = (raw.raw_data or {}).get('_perf_metrics') if raw.raw_data else None
            if perf:
                chat_msg.perf_metrics = PerformanceMetrics(**perf)
        agent_messages.append(chat_msg)

    output = ModelOutput(
        model=model.name,
        choices=[ChatCompletionChoice.from_content(res.model_dump_json(indent=2))],
    )
    return InferenceResult(output=output, messages=agent_messages or None)
