# Copyright (c) Alibaba, Inc. and its affiliates.
import json
from typing import Any, Dict, List, Optional, Tuple, Union

from evalscope.api.benchmark import BenchmarkMeta, FunctionCallAdapter
from evalscope.api.dataset import Sample
from evalscope.api.evaluator import TaskState
from evalscope.api.messages import dict_to_chat_message
from evalscope.api.metric import AggScore, SampleScore, Score
from evalscope.api.registry import register_benchmark
from evalscope.api.tool import ToolInfo
from evalscope.constants import Tags
from evalscope.metrics import macro_mean
from evalscope.report import Report, Subset
from evalscope.report.report import normalize_score


def _normalize_should_call_tool(value: Any) -> bool:
    """Coerce labels exported as strings or null ('false', '0', None) to a real bool."""
    if isinstance(value, str):
        return value.strip().lower() in ('true', '1')
    return bool(value)


@register_benchmark(
    BenchmarkMeta(
        name='general_fc',
        evaluation_version='v1.2',
        pretty_name='General-FunctionCalling',
        description="""
## Overview

General-FunctionCalling is a customizable benchmark for evaluating function calling (tool use) capabilities of language models. It tests both the decision to call tools and the accuracy of generated function calls.

## Task Description

- **Task Type**: Function Calling / Tool Use Evaluation
- **Input**: Messages with available tool definitions
- **Output**: Function calls with valid arguments
- **Flexibility**: Supports custom datasets via local files

## Key Features

- Evaluates function calling decision accuracy
- Schema validation for function arguments
- Comprehensive metrics (F1, precision, recall)
- Custom dataset support via local file loading
- JSON schema-based argument validation

## Evaluation Notes

- Default configuration uses **0-shot** evaluation
- Metrics: **tool_call_f1**, **schema_accuracy**, count metrics
- Aggregation: **F1** score
- Validates function calls against JSON schema
- See [User Guide](https://evalscope.readthedocs.io/en/latest/advanced_guides/custom_dataset/llm.html#fc) for dataset format
""",  # noqa: E501
        tags=[Tags.FUNCTION_CALLING, Tags.CUSTOM, Tags.AGENT],
        dataset_id='evalscope/GeneralFunctionCall-Test',
        metric_list=[
            'count_finish_reason_tool_call',
            'count_successful_tool_call',
            'schema_accuracy',
            'tool_call_f1',
        ],
        primary_metric='tool_call_f1',
        aggregation='f1',
        eval_split='test',
    )
)
class GeneralFCAdapter(FunctionCallAdapter):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)

    def load_from_disk(self, **kwargs):
        return super().load_from_disk(use_local_loader=True)

    def record_to_sample(self, record: Dict[str, Any]) -> Sample:
        messages = record.get('messages', [])
        tools = record.get('tools', [])
        should_call_tool = _normalize_should_call_tool(record.get('should_call_tool', False))

        # In case the fields are stored as JSON strings
        if isinstance(messages, str):
            messages = json.loads(messages)
        if isinstance(tools, str):
            tools = json.loads(tools)

        # Convert to Sample
        return Sample(
            input=[dict_to_chat_message(msg) for msg in messages],
            target='',
            tools=[ToolInfo.model_validate(tool['function']) for tool in tools],
            metadata={
                'should_call_tool': should_call_tool,
                'tools': tools,
            },
        )

    def match_score(self, original_prediction, filtered_prediction, reference, task_state: TaskState) -> Score:
        score = Score(
            prediction=original_prediction,
            extracted_prediction=filtered_prediction,
        )

        model_output = task_state.output
        should_call_tool = _normalize_should_call_tool(task_state.metadata.get('should_call_tool', False))
        if model_output.error:
            score.value = {
                'passed': 0,
                'finish_reason_tool_call': 0,
                'successful_tool_call': 0,
                'should_call_tool': int(should_call_tool),
            }
            score.metadata = {
                'error_reason': f'Model inference error: {model_output.error}',
            }

        else:
            finish_reason = model_output.stop_reason
            tool_calls = model_output.message.tool_calls or []
            tools = task_state.metadata['tools']

            is_call_tool = finish_reason == 'tool_calls'
            # When model calls tool, use the tool calls from model output
            if is_call_tool:
                score.prediction = task_state.messages_markdown
                score.extracted_prediction = task_state.messages_markdown
            is_valid_tool_call, error_reason = (
                self.validate_tool_call(tool_calls, tools) if is_call_tool else (False, '')
            )
            is_call_successful = is_call_tool and is_valid_tool_call
            if should_call_tool:
                passed = is_call_successful
            else:
                passed = not is_call_tool
            score.value = {
                'passed': passed,
                'finish_reason_tool_call': int(is_call_tool),
                'successful_tool_call': int(is_call_successful),
                'should_call_tool': int(should_call_tool),
            }
            score.metadata = {
                'error_reason': error_reason,
            }

        return score

    def aggregate_scores(self, sample_scores: List[SampleScore]) -> List[AggScore]:
        """
        Aggregate General-FunctionCalling metrics:
        - count_finish_reason_tool_call: number of samples with finish_reason == 'tool_calls'.
        - count_successful_tool_call: number of schema-valid tool calls among attempts.
        - schema_accuracy: valid tool calls / attempted tool calls (0.0 if no attempts).
        - tool_call_f1: F1 over whether a tool should be called vs. model predicted tool call.
        """
        attempts = valid = expected = hits = 0
        for sample in sample_scores:
            values = sample.score.value or {}
            called = int(values.get('finish_reason_tool_call', 0))
            should_call = int(values.get('should_call_tool', 0))
            attempts += called
            valid += int(values.get('successful_tool_call', 0))
            expected += should_call
            hits += called * should_call

        # Keep integer terms: subset scores are rounded before the report combines them.
        def ratio(name: str, numerator: int, denominator: int) -> AggScore:
            return AggScore(
                metric_name=name,
                score=numerator / denominator if denominator else 0.0,
                num=len(sample_scores),
                metadata={'numerator': numerator, 'denominator': denominator},
            )

        return [
            # Predicted positives + actual positives = 2 TP + FP + FN.
            ratio('tool_call_f1', 2 * hits, attempts + expected),
            AggScore(metric_name='count_finish_reason_tool_call', score=attempts, num=len(sample_scores)),
            AggScore(metric_name='count_successful_tool_call', score=valid, num=len(sample_scores)),
            ratio('schema_accuracy', valid, attempts),
        ]

    def _on_generate_report(self, scores: dict[str, list[AggScore]], model_name: str) -> Report:
        report = super()._on_generate_report(scores, model_name)

        def pooled(name: str, subsets: list[Subset]) -> float:
            if name in ('count_finish_reason_tool_call', 'count_successful_tool_call'):
                return sum(s.score for s in subsets)
            numerator = sum(s.metadata['numerator'] for s in subsets)
            denominator = sum(s.metadata['denominator'] for s in subsets)
            return normalize_score(numerator / denominator) if denominator else 0.0

        for metric in report.metrics:
            name = metric.identity.name
            for category in metric.categories:
                category.score = pooled(name, category.subsets)
            metric.score = pooled(name, [s for category in metric.categories for s in category.subsets])
            metric.macro_score = normalize_score(macro_mean([c for c in metric.categories if c.num > 0]))
        return report
