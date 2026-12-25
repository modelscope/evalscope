# Copyright (c) Alibaba, Inc. and its affiliates.
# flake8: noqa: E501

import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional, Union, cast

from evalscope.api.benchmark import BenchmarkMeta, MultiTurnAdapter
from evalscope.api.dataset import DatasetDict, DatasetHub, Sample
from evalscope.api.evaluator import TaskState
from evalscope.api.messages.chat_message import ChatMessage, ChatMessageSystem, ChatMessageUser
from evalscope.api.metric import AggScore, SampleScore, Score
from evalscope.api.mixin import CodeExecutionSandboxMixin
from evalscope.api.mixin.code_execution_sandbox_mixin import add_completion_marker, reached_completion_marker
from evalscope.api.registry import register_benchmark
from evalscope.api.sandbox import DockerImageSpec
from evalscope.constants import Tags
from evalscope.utils.logger import get_logger

from .prompt_templates import (
    INITIAL_PROMPT,
    INITIAL_PROMPT_PROVIDE_BACKGROUND,
    SUBPROBLEM_PROMPT,
    SUBPROBLEM_PROMPT_PROVIDE_BACKGROUND,
)

logger = get_logger()


@register_benchmark(
    BenchmarkMeta(
        name='scicode',
        execution_environments=('docker', 'e2b', 'volcengine'),
        pretty_name='SciCode',
        tags=[Tags.CODING],
        description="""
## Overview

SciCode is a challenging benchmark designed to evaluate language model capabilities in generating code for solving realistic scientific research problems. It covers 16 subdomains from 5 major domains: Physics, Math, Material Science, Biology, and Chemistry.

## Task Description

- **Task Type**: Scientific Code Generation
- **Input**: Multi-step scientific problem with subproblems
- **Output**: Python code solving each subproblem
- **Domains**: Physics, Math, Material Science, Biology, Chemistry

## Key Features

- Problems converted from real research scenarios
- 16 subdomains across 5 scientific domains
- Multi-step problems with knowledge recall, reasoning, and synthesis
- Optional scientific background information available
- Requires sandbox environment for safe code execution

## Evaluation Notes

- Supports E2B with an image or template containing the benchmark dependencies and test data; provider-specific template requirements are described in the [sandbox guide](https://evalscope.readthedocs.io/en/latest/user_guides/sandbox.html#e2b).
- **Sandbox environment required** for code execution
- Refer to [sandbox documentation](https://evalscope.readthedocs.io/en/latest/user_guides/sandbox.html)
- Two metrics tracked:
  - `main_problem_pass_rate`: Complete problem solved
  - `subproblem_pass_rate`: Individual subproblem success rate
- Configure `provide_background` to include scientific context
- Uses custom Docker image `scicode-benchmark:latest` (auto-built locally from bundled Dockerfile on first run)
""",  # noqa: E501
        dataset_id='evalscope/SciCode',
        metric_list=['main_problem_pass_rate', 'subproblem_pass_rate'],
        primary_metric='main_problem_pass_rate',
        eval_split='test',
        evaluation_version='v1.3',
        review_timeout=300,
        prompt_template=INITIAL_PROMPT,
        extra_params={
            'provide_background': {
                'type': 'bool',
                'value': False,
                'description': "Include scientific background information written by scientists for the problem in the model's prompt.",
            }
        },
        sandbox_config={
            'image': 'scicode-benchmark:latest',
            'tools_config': {'shell_executor': {}, 'python_executor': {}},
        },
    )
)
class SciCodeAdapter(CodeExecutionSandboxMixin, MultiTurnAdapter):
    """
    SciCode adapter using the new data processing framework.

    Drives a per-sample multi-turn conversation via the ``MultiTurnAdapter``
    hook set: one turn per subproblem, with a sample-specific system prompt
    seeded into the history and a full conversation rendering exposed via
    ``TaskState.output`` for downstream display.
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)

        self.provide_background = self.extra_params.get('provide_background', False)
        self.system_prompt = INITIAL_PROMPT_PROVIDE_BACKGROUND if self.provide_background else INITIAL_PROMPT
        self.prompt_template = SUBPROBLEM_PROMPT_PROVIDE_BACKGROUND if self.provide_background else SUBPROBLEM_PROMPT
        self.docker_path = Path(__file__).parent / 'docker'

    def load(self) -> tuple[DatasetDict, Optional[DatasetDict]]:
        """Prepare the grading data before loading the standard evaluation split."""
        hub = DatasetHub(
            data_id_or_path=self.dataset_id,
            data_source=self.dataset_hub,
            revision=self.dataset_revision,
            force_redownload=self.force_redownload,
            cache_dir=self.dataset_dir,
        )
        self._prepare_grading_data(hub)
        return super().load()

    def _prepare_grading_data(self, hub: DatasetHub) -> None:
        test_data_path = self.docker_path / 'test_data.h5'
        source_path = hub.download_file('test_data.h5')
        if Path(source_path).resolve() != test_data_path.resolve():
            shutil.copyfile(source_path, test_data_path)

    def record_to_sample(self, record: Dict[str, Any]) -> Sample:
        """
        Convert a record to a sample.
        """
        return Sample(input=[ChatMessageUser(content=record['problem_id'])], metadata=record)

    def get_max_turns(self, sample: Sample) -> int:
        """One turn per subproblem."""
        return len(sample.metadata['sub_steps'])

    def initialize_history(self, sample: Sample) -> list:
        """Seed the conversation with the per-sample system prompt."""
        system_prompt = self.system_prompt.format(required_dependencies=sample.metadata['required_dependencies'])
        return [ChatMessageSystem(content=system_prompt)]

    def build_turn_prompt(
        self,
        sample: Sample,
        history: list,
        turn_index: int,
    ) -> Optional[Union[str, ChatMessage]]:
        """Return the user prompt for the ``turn_index``-th subproblem."""
        subproblem = sample.metadata['sub_steps'][turn_index]
        logger.info(f'Submitting subproblem {subproblem["step_number"]} to model...')
        return ChatMessageUser(content=self.prompt_template.format(**subproblem))

    def match_score(self, original_prediction, filtered_prediction, reference, task_state):
        """
        Calculate the score for a sample.
        """
        # Verify each subproblem
        subproblem_scorers = [
            self._verify_subproblem(subproblem=subproblem, state=task_state)
            for subproblem in task_state.metadata['sub_steps']
        ]

        # Combine subproblem scores into a main problem score
        result = {}
        meta = {}
        for score in subproblem_scorers:
            for k, v in score.value.items():
                result[k] = v
                meta[k] = score.metadata

        # Main problem is solved if all subproblems are solved
        main_problem = all(value == 1 for value in cast(dict[str, Any], result).values())

        score = Score(
            value={
                'main_problem': 1.0 if main_problem else 0.0,
                **result,
            },
            metadata=meta,
            prediction=original_prediction,
            extracted_prediction=filtered_prediction,
            main_score_name='main_problem',
        )
        return score

    def aggregate_scores(self, sample_scores: List[SampleScore]) -> List[AggScore]:
        """
        Aggregate scores across all samples.
        """
        subproblem_solved = 0
        subproblem_count = 0
        main_problem_solved = 0
        main_problem_count = len(sample_scores)
        for sample_score in sample_scores:
            for k, v in sample_score.score.value.items():
                if k == 'main_problem':
                    if v == 1.0:
                        main_problem_solved += 1
                else:
                    subproblem_count += 1
                    if v == 1.0:
                        subproblem_solved += 1
        agg_scores = [
            AggScore(
                metric_name='main_problem_pass_rate',
                score=main_problem_solved / main_problem_count if main_problem_count > 0 else 0.0,
                num=main_problem_count,
            ),
            AggScore(
                metric_name='subproblem_pass_rate',
                score=subproblem_solved / subproblem_count if subproblem_count > 0 else 0.0,
                num=subproblem_count,
            ),
        ]
        return agg_scores

    def get_sandbox_image_spec(self) -> DockerImageSpec:
        """Return the benchmark-level Docker image used by the sandbox pool."""
        return DockerImageSpec(
            name_prefix='scicode-benchmark',
            context_dir=self.docker_path.as_posix(),
            dockerfile=(self.docker_path / 'Dockerfile').as_posix(),
            cache_key_parts=['sandbox', 'scicode-benchmark:latest'],
        )

    def _verify_subproblem(self, subproblem: Dict[str, Any], state: TaskState) -> Score:
        """
        Verify if a subproblem is correct.

        A subproblem is considered correct if all its test cases run and pass i.e. execute without erroring.
        """
        code = self._compose_code(subproblem, state)
        try:
            result, passed = self._run_tests(code)
            explanation = self._format_explanation(subproblem, code, result, passed)

            return Score(
                value={subproblem['step_number']: 1.0 if passed else 0.0},
                metadata={'executed_code': code, 'execution_result': result, 'explanation': explanation},
            )
        except Exception as e:
            return Score(
                value={subproblem['step_number']: 0.0},
                metadata={'executed_code': code, 'explanation': f'An error occurred during code execution: {e}'},
            )

    def _run_tests(self, code: str) -> tuple[Dict[str, Any], bool]:
        """Run a composed script and return the sandbox result and whether all its tests ran and passed."""
        program, marker = add_completion_marker(code)
        result = self.execute_code_in_sandbox(code=program, timeout=self.review_timeout, language='python')
        return result, reached_completion_marker(result, marker)

    def _compose_code(self, subproblem: Dict[str, Any], state: TaskState) -> str:
        """
        Compose code to be executed.

        This consists of:
            * dependencies, as defined for the main problem in state.metadata["dependencies"]
            * functions definitions produced by each previous subproblems
            * the code produced in response to **this** subproblem
            * the tests associated with **this** subproblem

        """
        from .util import get_generated_code, subproblem_str_to_int

        subproblem_no = subproblem['step_number']
        test_cases = subproblem['test_cases']

        # Collect dependencies and the model's subproblem solutions.
        code_sections: List[str] = []
        code_sections.append(state.metadata['required_dependencies'])

        code_sections.append('from test_util import are_dicts_close, cmp_tuple_or_list')
        code_sections += get_generated_code(state)[: subproblem_str_to_int(subproblem_no)]

        # Collect test cases and data.
        code_sections.append('# Test cases:')
        code_sections.append('from process_data import process_hdf5_to_tuple')
        code_sections.append(f"targets = process_hdf5_to_tuple('{subproblem_no}', {len(test_cases)})")

        for i, test_case in enumerate(test_cases):
            code_sections.append(f'target = targets[{i}]')
            code_sections.append(test_case)

        # Compose code sections to a single string.
        code = '\n'.join(code_sections)
        # Remove unused imports to avoid issues during execution.
        code = code.replace('from scicode.compare.cmp import cmp_tuple_or_list', '').replace(
            'from scicode.compare.cmp import are_dicts_close', ''
        )
        return code

    def _format_explanation(self, subproblem: Dict[str, Any], code: str, result: Dict, passed: bool) -> str:
        """Format the score explanation, based on the result of code execution."""
        subproblem_no = subproblem['step_number']
        explanation = ''
        if passed:
            explanation += f'All test cases passed for subproblem {subproblem_no}.\n'
        else:
            explanation += 'Code did not pass all test cases.\n'
            if result.get('status') == 'success':
                explanation += 'The script exited with code 0 without printing the marker that follows its tests.\n'
            if result.get('stderr'):
                explanation += f'Error details:\n```python\n{result["stderr"]}\n```\n'
        return explanation
