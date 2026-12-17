from typing import Any, Dict, List, Optional

from tau_bench.agents.base import Agent
from tau_bench.agents.tool_calling_agent import message_to_action
from tau_bench.envs import get_env
from tau_bench.envs.base import Env
from tau_bench.envs.user import LLMUserSimulationEnv
from tau_bench.types import RESPOND_ACTION_NAME, SolveResult

from evalscope.api.dataset import Sample
from evalscope.api.evaluator import InferenceResult, InferenceReturn
from evalscope.api.messages import dict_to_chat_message
from evalscope.api.model import Model, ModelOutput
from evalscope.api.model.model_output import ChatCompletionChoice
from evalscope.api.tool import ToolInfo
from evalscope.models.utils.openai import openai_chat_choices
from evalscope.utils.logger import get_logger

logger = get_logger()


class _EvalScopeUser(LLMUserSimulationEnv):
    def __init__(self, model: Model) -> None:
        # The base constructor calls reset() without a task. Let Env.reset supply the first instruction.
        self._model = model
        self.messages: List[Dict[str, Any]] = []
        self.total_cost = 0.0

    def generate_next_message(self, messages: List[Dict[str, Any]]) -> str:
        """Generate and record a reply in this episode's user history."""
        reply = self._model.generate(input=[dict_to_chat_message(msg) for msg in messages]).completion
        self.messages.append({'role': 'assistant', 'content': reply})
        return reply


def create_env(env_name: str, task_split: str, task_index: int = 0) -> Env:
    """Create an environment without triggering a native LLM call during construction."""
    # The human strategy is idle until reset. Inference replaces it before the first reset.
    return get_env(
        env_name=env_name,
        user_strategy='human',
        user_model='dummy',
        task_split=task_split,
        task_index=task_index,
    )


class _EvalScopeAgent(Agent):
    def __init__(self, model: Model) -> None:
        self._model = model

    def solve(
        self,
        env: Env,
        task_index: Optional[int] = None,
        max_num_steps: int = 30,
    ) -> SolveResult:
        """Run the tool-calling loop with this episode's agent model."""
        env_reset_res = env.reset(task_index=task_index)
        obs = env_reset_res.observation
        info = env_reset_res.info.model_dump()
        reward = 0.0
        messages: List[Dict[str, Any]] = [
            {'role': 'system', 'content': env.wiki},
            {'role': 'user', 'content': obs},
        ]

        for step_index in range(max_num_steps):
            res = self._model.generate(
                input=[dict_to_chat_message(msg) for msg in messages],
                tools=[ToolInfo.model_validate(tool['function']) for tool in env.tools_info],
            )
            oai_res = openai_chat_choices(res.choices, include_reasoning=False)

            next_message = oai_res[0].message.model_dump(exclude_none=True)
            # Stash per-call perf_metrics on the dict so _to_agent_messages can
            # re-attach it to the resulting ChatMessageAssistant. Stripped
            # before the dict is passed back into model.generate next step.
            if res.message.perf_metrics is not None:
                next_message['_perf_metrics'] = res.message.perf_metrics.model_dump()

            action = message_to_action(next_message)

            env_response = env.step(action)
            reward = env_response.reward
            info = {**info, **env_response.info.model_dump()}

            if action.name != RESPOND_ACTION_NAME:
                next_message['tool_calls'] = next_message['tool_calls'][:1]
                messages.extend(
                    [
                        next_message,
                        {
                            'role': 'tool',
                            'tool_call_id': next_message['tool_calls'][0]['id'],
                            'name': next_message['tool_calls'][0]['function']['name'],
                            'content': env_response.observation,
                        },
                    ]
                )
            else:
                messages.extend(
                    [
                        next_message,
                        {'role': 'user', 'content': env_response.observation},
                    ]
                )
            logger.debug(f'Task: {task_index} Step: {step_index} finished')

            if env_response.done:
                break

        return SolveResult(
            reward=reward,
            info=info,
            messages=messages,
            total_cost=0,
        )


def predict(model: Model, sample: Sample, user_model: Model) -> InferenceReturn:
    """
    Generate predictions for tau_bench tasks using the agent and simulated user models.

    Returns either an :class:`InferenceResult` (success path, includes the
    full conversation messages for visualization) or a plain
    :class:`ModelOutput` (error path).
    """
    try:
        task_index = sample.metadata['task_index']
        env = create_env(sample.metadata['env_name'], task_split='test', task_index=task_index)
        env.user = _EvalScopeUser(user_model)
        res = _EvalScopeAgent(model).solve(env, task_index)

        sample.metadata['task_result'] = res.model_dump(exclude_none=True)
        agent_messages = _to_agent_messages(res.messages)
        output = ModelOutput(
            model=model.name,
            choices=[ChatCompletionChoice.from_content(res.model_dump_json(indent=2))],
        )
        return InferenceResult(output=output, messages=agent_messages or None)

    except Exception as e:
        logger.error(f'Error in tau_bench prediction: {str(e)}')
        sample.metadata['task_result'] = {'reward': 0, 'error': str(e)}
        return ModelOutput(
            model=model.name,
            choices=[ChatCompletionChoice.from_content('')],
        )


def _to_agent_messages(raw_messages: List[Dict[str, Any]]):
    """Convert tau_bench raw message dicts into ChatMessage objects for visualization."""
    from evalscope.api.messages import ChatMessage, ChatMessageAssistant, dict_to_chat_message
    from evalscope.api.messages.perf_metrics import PerformanceMetrics

    converted: List[ChatMessage] = []
    for msg in raw_messages or []:
        try:
            perf = msg.pop('_perf_metrics', None) if isinstance(msg, dict) else None
            chat_msg = dict_to_chat_message(msg)
            if perf and isinstance(chat_msg, ChatMessageAssistant):
                chat_msg.perf_metrics = PerformanceMetrics(**perf)
            converted.append(chat_msg)
        except Exception as e:
            logger.debug(f'Skipping unconvertible tau_bench message: {e}')
    return converted
