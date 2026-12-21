"""Tool-call argument validation against the schema advertised to the model.

``NativeAgentConfig.validate_tool_arguments`` makes :class:`ToolExecutor` check
every call against the ``ToolInfo.parameters`` the model was shown before
dispatching it. A violating call is not executed; the model receives the
violation as a ``parsing`` tool error, the same path an unregistered tool
already takes, so the loop keeps going and the trace shows what happened.
"""

import asyncio
import unittest
from typing import Any, Dict, List, Optional
from unittest.mock import AsyncMock, MagicMock, patch

import evalscope  # noqa: F401 - trigger strategy registration
from evalscope.agent.runner import run_native_agent
from evalscope.agent.tools.submit import SUBMIT_TOOL_INFO
from evalscope.api.agent import AgentContext, AgentLoop, AgentLoopResult, AgentTrace, EventType, ToolExecutor
from evalscope.api.agent.runner import run_agent_loop
from evalscope.api.agent.types import NativeAgentConfig
from evalscope.api.benchmark.adapters import AgentLoopAdapter
from evalscope.api.dataset import Sample
from evalscope.api.messages import ChatMessageAssistant, ChatMessageTool, ChatMessageUser
from evalscope.api.model.model_output import ChatCompletionChoice, ModelOutput
from evalscope.api.registry import get_strategy
from evalscope.api.tool import (
    ToolCall,
    ToolCallError,
    ToolFunction,
    ToolInfo,
    ToolParams,
    parse_tool_call,
    validate_tool_arguments,
)
from evalscope.config import TaskConfig
from evalscope.utils.json_schema import JSONSchema

LOOKUP = ToolInfo(
    name='lookup',
    description='Look something up.',
    parameters=ToolParams(
        properties={'query': JSONSchema(type='string'), 'limit': JSONSchema(type='integer')},
        required=['query'],
    ),
)


def _call(args: Dict[str, Any], *, name: str = 'lookup', call_id: str = 'c1') -> ToolCall:
    return ToolCall(id=call_id, function=ToolFunction(name=name, arguments=args))


def _submit(answer: str = 'done') -> ToolCall:
    return ToolCall(id='submit', function=ToolFunction(name='submit', arguments={'answer': answer}))


def _submit_with(args: Dict[str, Any]) -> ToolCall:
    return ToolCall(id='submit', function=ToolFunction(name='submit', arguments=args))


def _output(tool_calls: Optional[List[ToolCall]] = None, content: str = '') -> ModelOutput:
    msg = ChatMessageAssistant(content=content, tool_calls=tool_calls)
    return ModelOutput(model='mock', choices=[ChatCompletionChoice(message=msg, stop_reason='stop')])


class TestValidateToolArguments(unittest.TestCase):
    """The validator judges a call against exactly the schema the model was shown."""

    def test_valid_arguments_pass(self):
        self.assertIsNone(validate_tool_arguments(_call({'query': 'x', 'limit': 3}), LOOKUP))

    def test_missing_required_property_is_reported(self):
        self.assertEqual(validate_tool_arguments(_call({'limit': 3}), LOOKUP), "'query' is a required property")

    def test_wrong_type_reports_the_property_path(self):
        violation = validate_tool_arguments(_call({'query': 'x', 'limit': 'abc'}), LOOKUP)
        self.assertEqual(violation, "'abc' is not of type 'integer' (at 'limit')")

    def test_unexpected_property_is_rejected(self):
        """``ToolParams`` advertises ``additionalProperties: false``, so an extra key breaks the contract too."""
        violation = validate_tool_arguments(_call({'query': 'x', 'page': 2}), LOOKUP)
        self.assertIn("'page' was unexpected", violation)

    def test_uncompilable_schema_is_treated_as_unconstrained(self):
        """A duplicated ``required`` entry violates the metaschema; the call must still go through."""
        broken = ToolInfo(
            name='broken',
            description='d',
            parameters=ToolParams(properties={'query': JSONSchema(type='string')}, required=['query', 'query']),
        )
        self.assertIsNone(validate_tool_arguments(_call({'anything': 1}, name='broken'), broken))


class TestToolExecutorValidation(unittest.TestCase):
    """A violating call is refused before the handler runs; everything else is unchanged."""

    def setUp(self):
        self.calls: List[Dict[str, Any]] = []

        async def lookup(call: ToolCall, env: Any) -> str:
            self.calls.append(call.function.arguments)
            return 'found'

        async def echo(call: ToolCall, env: Any) -> str:
            self.calls.append(call.function.arguments)
            return 'echo'

        self.handlers = {'lookup': lookup, 'echo': echo}

    def _executor(self) -> ToolExecutor:
        return ToolExecutor(handlers=self.handlers, environment=None, tool_infos=[LOOKUP], validate_arguments=True)

    def test_valid_call_is_dispatched(self):
        observation, error, _ = asyncio.run(self._executor().execute(_call({'query': 'x'})))
        self.assertIsNone(error)
        self.assertEqual(observation, 'found')
        self.assertEqual(self.calls, [{'query': 'x'}])

    def test_violating_call_is_not_dispatched(self):
        observation, error, _ = asyncio.run(self._executor().execute(_call({'limit': 3})))
        self.assertIsInstance(error, ToolCallError)
        self.assertEqual(error.type, 'parsing')
        self.assertIn("Invalid arguments for tool 'lookup'", observation)
        self.assertIn("'query' is a required property", observation)
        self.assertEqual(self.calls, [])

    def test_tool_without_schema_is_dispatched_unvalidated(self):
        observation, error, _ = asyncio.run(self._executor().execute(_call({'whatever': 1}, name='echo')))
        self.assertIsNone(error)
        self.assertEqual(observation, 'echo')

    def test_validation_is_off_by_default(self):
        executor = ToolExecutor(handlers=self.handlers, environment=None, tool_infos=[LOOKUP])
        _, error, _ = asyncio.run(executor.execute(_call({'limit': 3})))
        self.assertIsNone(error)
        self.assertEqual(self.calls, [{'limit': 3}])

    def test_unknown_tool_still_reports_unknown(self):
        _, error, _ = asyncio.run(self._executor().execute(_call({'query': 'x'}, name='missing')))
        self.assertEqual(error.type, 'unknown')


class TestLoopIntegration(unittest.TestCase):

    def test_rejected_call_reaches_the_model_and_the_trace(self):
        seen: List[Dict[str, Any]] = []

        async def lookup(call: ToolCall, env: Any) -> str:
            seen.append(call.function.arguments)
            return 'found'

        model = MagicMock()
        model.generate_async = AsyncMock(
            side_effect=[
                _output([_call({'limit': 3}, call_id='bad')]),
                _output([_call({'query': 'x'}, call_id='good')]),
                _output([_submit('x')]),
            ]
        )
        executor = ToolExecutor(
            handlers={'lookup': lookup}, environment=None, tool_infos=[LOOKUP], validate_arguments=True
        )
        loop = AgentLoop(
            model=model, strategy=get_strategy('function_calling')(), tool_executor=executor, max_steps=5
        )
        ctx = AgentContext(sample_id='s', messages=[ChatMessageUser(content='go')], tools=[LOOKUP])

        result = asyncio.run(loop.run(ctx))

        rejected = result.messages[2]
        self.assertIsInstance(rejected, ChatMessageTool)
        self.assertEqual(rejected.error.type, 'parsing')
        self.assertIn("'query' is a required property", rejected.text)
        # The handler only ever saw the corrected call.
        self.assertEqual(seen, [{'query': 'x'}])
        tool_results = [ev for ev in result.trace.events if ev.type == EventType.TOOL_RESULT]
        self.assertEqual([ev.payload['error'] for ev in tool_results], ['parsing', None])
        self.assertEqual(result.final_output.message.tool_calls[0].function.name, 'submit')

    def test_invalid_submit_is_rejected_before_termination(self):
        cases = [
            ({}, "'answer' is a required property"),
            ({'answer': 1}, "1 is not of type 'string' (at 'answer')"),
            ({'answer': 'done', 'extra': True}, "'extra' was unexpected"),
        ]
        for strategy_name in ('function_calling', 'react'):
            for arguments, expected_error in cases:
                with self.subTest(strategy=strategy_name, arguments=arguments):
                    model = MagicMock()
                    model.generate_async = AsyncMock(
                        side_effect=[_output([_submit_with(arguments)]), _output([_submit('done')])]
                    )
                    result = run_agent_loop(
                        model=model,
                        strategy=get_strategy(strategy_name)(),
                        handlers={},
                        environment=None,
                        initial_messages=[ChatMessageUser(content='go')],
                        all_tools=[],
                        max_steps=3,
                        sample_id='s',
                        trace_strategy_name=strategy_name,
                        trace_env_name=None,
                        validate_tool_arguments=True,
                    )

                    tool_message = next(message for message in result.messages if isinstance(message, ChatMessageTool))
                    self.assertIsInstance(tool_message, ChatMessageTool)
                    self.assertEqual(tool_message.error.type, 'parsing')
                    self.assertIn(expected_error, tool_message.text)
                    tool_results = [event for event in result.trace.events if event.type == EventType.TOOL_RESULT]
                    self.assertEqual([event.payload['error'] for event in tool_results], ['parsing'])
                    self.assertEqual(result.final_output.message.tool_calls[0].function.arguments, {'answer': 'done'})

    def test_invalid_submit_keeps_sibling_calls_of_the_turn(self):
        for strategy_name in ('function_calling', 'react'):
            with self.subTest(strategy=strategy_name):
                seen: List[Dict[str, Any]] = []

                async def lookup(call: ToolCall, env: Any) -> str:
                    seen.append(call.function.arguments)
                    return 'found'

                model = MagicMock()
                model.generate_async = AsyncMock(
                    side_effect=[
                        _output(
                            [
                                _call({'query': 'x'}, call_id='lookup_1'),
                                _submit_with({'answer': 1}),
                            ]
                        ),
                        _output([_submit('42')]),
                    ]
                )
                strategy = get_strategy(strategy_name)()
                result = run_agent_loop(
                    model=model,
                    strategy=strategy,
                    handlers={'lookup': lookup},
                    environment=None,
                    initial_messages=[ChatMessageUser(content='go')],
                    all_tools=[LOOKUP],
                    max_steps=3,
                    sample_id='s',
                    trace_strategy_name=strategy_name,
                    trace_env_name=None,
                    validate_tool_arguments=True,
                )

                answered = {m.tool_call_id: m for m in result.messages if isinstance(m, ChatMessageTool)}
                self.assertEqual(set(answered), {'lookup_1', 'submit'})
                self.assertIsNone(answered['lookup_1'].error)
                self.assertEqual(answered['lookup_1'].text, 'found')
                self.assertEqual(answered['submit'].error.type, 'parsing')
                self.assertEqual(seen, [{'query': 'x'}])
                self.assertEqual(strategy.extract_final_answer(result), '42')

    def test_rejected_submit_does_not_leak_into_final_answer_when_episode_ends_without_valid_submit(self):
        cases = [
            {'answer': 1},
            {'answer': 'draft', 'extra': True},
        ]
        for strategy_name in ('function_calling', 'react'):
            for bad_args in cases:
                with self.subTest(strategy=strategy_name, arguments=bad_args):
                    async def lookup(call: ToolCall, env: Any) -> str:
                        return 'found'

                    model = MagicMock()
                    model.generate_async = AsyncMock(
                        side_effect=[
                            _output([ToolCall(id='s1', function=ToolFunction(name='submit', arguments=bad_args))]),
                            _output([_call({'query': 'x'}, call_id='c1')], content='fallback text'),
                        ]
                    )
                    strategy = get_strategy(strategy_name)()
                    result = run_agent_loop(
                        model=model,
                        strategy=strategy,
                        handlers={'lookup': lookup},
                        environment=None,
                        initial_messages=[ChatMessageUser(content='go')],
                        all_tools=[LOOKUP],
                        max_steps=2,
                        sample_id='s',
                        trace_strategy_name=strategy_name,
                        trace_env_name=None,
                        validate_tool_arguments=True,
                    )

                    self.assertEqual(strategy.extract_final_answer(result), 'fallback text')

    def test_reused_submit_call_id_after_rejection_still_extracts_accepted_submit(self):
        for strategy_name in ('function_calling', 'react'):
            with self.subTest(strategy=strategy_name):
                model = MagicMock()
                model.generate_async = AsyncMock(
                    side_effect=[
                        _output([ToolCall(id='dup', function=ToolFunction(name='submit', arguments={'answer': 1}))]),
                        _output(
                            [ToolCall(id='dup', function=ToolFunction(name='submit', arguments={'answer': 'final'}))]
                        ),
                    ]
                )
                strategy = get_strategy(strategy_name)()
                result = run_agent_loop(
                    model=model,
                    strategy=strategy,
                    handlers={},
                    environment=None,
                    initial_messages=[ChatMessageUser(content='go')],
                    all_tools=[],
                    max_steps=3,
                    sample_id='s',
                    trace_strategy_name=strategy_name,
                    trace_env_name=None,
                    validate_tool_arguments=True,
                )

                self.assertEqual(strategy.extract_final_answer(result), 'final')

    def test_disabled_submit_tool_is_not_extracted_as_final_answer(self):
        strategy = get_strategy('function_calling')(include_submit_tool=False)
        model = MagicMock()
        model.generate_async = AsyncMock(
            side_effect=[
                _output([_submit('not_a_submission')]),
                _output(content='plain fallback'),
                _output(content='plain fallback'),
                _output(content='plain fallback'),
            ]
        )
        result = run_agent_loop(
            model=model,
            strategy=strategy,
            handlers={},
            environment=None,
            initial_messages=[ChatMessageUser(content='go')],
            all_tools=[],
            max_steps=5,
            sample_id='s',
            trace_strategy_name='function_calling',
            trace_env_name=None,
        )

        self.assertEqual(strategy.extract_final_answer(result), 'plain fallback')


CLEAR_CACHE = ToolInfo(
    name='clear_cache',
    description='Delete a cache directory.',
    parameters=ToolParams(properties={'path': JSONSchema(type='string')}, required=[]),
)

# Arguments cut off by the output token limit: the JSON never closes.
TRUNCATED_ARGUMENTS = '{"path": "/var/cache/ap'


class TestUnparsableArguments(unittest.TestCase):
    """A call whose arguments failed to parse is never run with the empty placeholder.

    ``parse_tool_call`` keeps such a call with ``arguments={}`` and the error in
    ``parse_error``. ``{}`` satisfies a schema whose parameters all have
    defaults, so dispatching it would run the tool on its defaults instead of
    the target the model was still writing.
    """

    def setUp(self):
        self.calls: List[Dict[str, Any]] = []

        async def clear_cache(call: ToolCall, env: Any) -> str:
            self.calls.append(call.function.arguments)
            return 'cleared'

        self.handlers = {'clear_cache': clear_cache}

    def _truncated_call(self, name: str = 'clear_cache', call_id: str = 'c1') -> ToolCall:
        tool = SUBMIT_TOOL_INFO if name == 'submit' else CLEAR_CACHE
        return parse_tool_call(call_id, name, TRUNCATED_ARGUMENTS, [tool])

    def test_parse_tool_call_keeps_the_error(self):
        call = self._truncated_call()
        self.assertEqual(call.function.arguments, {})
        self.assertIsNotNone(call.parse_error)

    def test_unparsable_call_is_not_dispatched(self):
        for validate in (False, True):
            with self.subTest(validate_arguments=validate):
                self.calls.clear()
                executor = ToolExecutor(
                    handlers=self.handlers, environment=None, tool_infos=[CLEAR_CACHE], validate_arguments=validate
                )
                observation, error, _ = asyncio.run(executor.execute(self._truncated_call()))
                self.assertIsInstance(error, ToolCallError)
                self.assertEqual(error.type, 'parsing')
                self.assertIn(TRUNCATED_ARGUMENTS, observation)
                self.assertEqual(self.calls, [])

    def test_unparsable_call_reaches_the_model_and_the_loop_continues(self):
        model = MagicMock()
        model.generate_async = AsyncMock(
            side_effect=[
                _output([self._truncated_call(call_id='cut')]),
                _output([_call({'path': '/var/cache/app/tmp'}, name='clear_cache', call_id='good')]),
                _output([_submit('done')]),
            ]
        )
        executor = ToolExecutor(handlers=self.handlers, environment=None, tool_infos=[CLEAR_CACHE])
        loop = AgentLoop(
            model=model, strategy=get_strategy('function_calling')(), tool_executor=executor, max_steps=5
        )
        ctx = AgentContext(sample_id='s', messages=[ChatMessageUser(content='go')], tools=[CLEAR_CACHE])

        result = asyncio.run(loop.run(ctx))

        rejected = result.messages[2]
        self.assertIsInstance(rejected, ChatMessageTool)
        self.assertEqual(rejected.error.type, 'parsing')
        self.assertEqual(self.calls, [{'path': '/var/cache/app/tmp'}])
        tool_results = [ev for ev in result.trace.events if ev.type == EventType.TOOL_RESULT]
        self.assertEqual([ev.payload['error'] for ev in tool_results], ['parsing', None])

    def test_unparsable_submit_does_not_end_the_episode(self):
        for strategy_name in ('function_calling', 'react'):
            with self.subTest(strategy=strategy_name):
                model = MagicMock()
                model.generate_async = AsyncMock(
                    side_effect=[_output([self._truncated_call(name='submit')]), _output([_submit('42')])]
                )
                result = run_agent_loop(
                    model=model,
                    strategy=get_strategy(strategy_name)(),
                    handlers={},
                    environment=None,
                    initial_messages=[ChatMessageUser(content='go')],
                    all_tools=[],
                    max_steps=3,
                    sample_id='s',
                    trace_strategy_name=strategy_name,
                    trace_env_name=None,
                )

                tool_message = next(message for message in result.messages if isinstance(message, ChatMessageTool))
                self.assertEqual(tool_message.error.type, 'parsing')
                submits = [event for event in result.trace.events if event.type == EventType.SUBMIT]
                self.assertEqual(len(submits), 1)
                self.assertEqual(get_strategy(strategy_name)().extract_final_answer(result), '42')

    def test_unparsable_submit_keeps_the_other_calls_of_the_turn(self):
        model = MagicMock()
        model.generate_async = AsyncMock(
            side_effect=[
                _output(
                    [
                        _call({'path': '/var/cache/app/tmp'}, name='clear_cache', call_id='cache'),
                        self._truncated_call(name='submit', call_id='cut'),
                    ]
                ),
                _output([_submit('42')]),
            ]
        )
        result = run_agent_loop(
            model=model,
            strategy=get_strategy('function_calling')(),
            handlers=self.handlers,
            environment=None,
            initial_messages=[ChatMessageUser(content='go')],
            all_tools=[CLEAR_CACHE],
            max_steps=3,
            sample_id='s',
            trace_strategy_name='function_calling',
            trace_env_name=None,
        )

        answered = {m.tool_call_id: m for m in result.messages if isinstance(m, ChatMessageTool)}
        self.assertEqual(set(answered), {'cache', 'cut'})
        self.assertIsNone(answered['cache'].error)
        self.assertEqual(answered['cut'].error.type, 'parsing')
        self.assertEqual(self.calls, [{'path': '/var/cache/app/tmp'}])
        self.assertEqual(get_strategy('function_calling')().extract_final_answer(result), '42')


class TestConfigPlumbing(unittest.TestCase):
    """The flag travels from NativeAgentConfig to the executor on both entry points."""

    def test_native_agent_config_defaults_to_off(self):
        self.assertFalse(NativeAgentConfig().validate_tool_arguments)

    def test_run_agent_loop_builds_a_validating_executor(self):
        built: Dict[str, Any] = {}
        real_executor = ToolExecutor

        def recording_executor(*args: Any, **kwargs: Any) -> ToolExecutor:
            built.update(kwargs)
            return real_executor(*args, **kwargs)

        model = MagicMock()
        model.generate_async = AsyncMock(return_value=_output([_submit()]))
        with patch('evalscope.api.agent.runner.ToolExecutor', side_effect=recording_executor):
            run_agent_loop(
                model=model,
                strategy=get_strategy('function_calling')(),
                handlers={},
                environment=None,
                initial_messages=[ChatMessageUser(content='go')],
                all_tools=[LOOKUP],
                max_steps=2,
                sample_id='s',
                trace_strategy_name='function_calling',
                trace_env_name=None,
                validate_tool_arguments=True,
            )
        self.assertTrue(built['validate_arguments'])
        self.assertEqual([tool.name for tool in built['tool_infos']], ['lookup', 'submit'])

    def test_run_native_agent_forwards_the_flag(self):
        seen: Dict[str, Any] = {}

        def fake_run_agent_loop(**kwargs: Any) -> AgentLoopResult:
            seen.update(kwargs)
            return AgentLoopResult(
                messages=[ChatMessageAssistant(content='raw')],
                final_output=_output(content='raw'),
                trace=AgentTrace(strategy='fake', max_steps=1),
            )

        class FakeStrategy:

            def __init__(self, **_: Any) -> None:
                pass

        with (
            patch('evalscope.agent.runner.get_strategy', lambda name: FakeStrategy),
            patch('evalscope.agent.runner.resolve_tools', lambda tools: {}),
            patch('evalscope.agent.runner.resolve_tool_infos', lambda tools: []),
            patch('evalscope.agent.runner.run_agent_loop', fake_run_agent_loop),
        ):
            run_native_agent(
                task_config=TaskConfig(
                    datasets=['demo'],
                    agent_config=NativeAgentConfig(strategy='fake', max_steps=1, validate_tool_arguments=True),
                ),
                model=object(),
                sample=Sample(id=1, input='do work', target='', metadata={}),
                build_sandbox_config=lambda _: None,
                extract_final_answer=lambda loop_result, strategy: 'final',
            )
        self.assertTrue(seen['validate_tool_arguments'])

    def test_agent_loop_adapter_forwards_the_flag(self):
        adapter = AgentLoopAdapter.__new__(AgentLoopAdapter)
        adapter._task_config = TaskConfig(model='dummy', agent_config=NativeAgentConfig(validate_tool_arguments=True))
        adapter.max_steps = 30
        loop_result = AgentLoopResult(
            messages=[],
            final_output=_output(content='answer'),
            trace=AgentTrace(strategy='function_calling', max_steps=30),
        )
        with patch('evalscope.api.agent.run_agent_loop', return_value=loop_result) as run_loop:
            adapter._on_inference(MagicMock(), Sample(input='hi'))
        self.assertTrue(run_loop.call_args.kwargs['validate_tool_arguments'])

    def test_agent_loop_adapter_defaults_to_off_without_native_config(self):
        adapter = AgentLoopAdapter.__new__(AgentLoopAdapter)
        adapter._task_config = TaskConfig(model='dummy')
        adapter.max_steps = 30
        loop_result = AgentLoopResult(
            messages=[],
            final_output=_output(content='answer'),
            trace=AgentTrace(strategy='function_calling', max_steps=30),
        )
        with patch('evalscope.api.agent.run_agent_loop', return_value=loop_result) as run_loop:
            adapter._on_inference(MagicMock(), Sample(input='hi'))
        self.assertFalse(run_loop.call_args.kwargs['validate_tool_arguments'])
