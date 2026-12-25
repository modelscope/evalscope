"""GAIA benchmark adapter.

Drives a multi-turn :class:`AgentLoop` per sample with the built-in
``react`` strategy and a single ``bash`` tool inside a Docker sandbox.
Per-sample attachment files (PDF / xlsx / images / ...) are exposed to the
agent via a per-sample read-only file mount at ``/shared_files``.

Mirrors the inspect_ai GAIA implementation
(https://github.com/UKGovernmentBEIS/inspect_evals/blob/main/src/inspect_evals/gaia/)
for prompt template, attachment exposure path and scorer; deviates by:

* Using only ``bash`` (no ``python`` or ``web_browser`` tool).
* Using ``python:3.11-slim`` instead of ``aisiuk/inspect-tool-support``.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, Optional

from evalscope.agent.tools.bash import BASH_TOOL_INFO, run_bash
from evalscope.api.agent import AgentEnvironment, AgentStrategy
from evalscope.api.benchmark import BenchmarkMeta
from evalscope.api.benchmark.adapters import AgentLoopAdapter
from evalscope.api.dataset import DatasetHub, Sample
from evalscope.api.evaluator import TaskState
from evalscope.api.metric import Score
from evalscope.api.registry import get_strategy, register_benchmark
from evalscope.api.sandbox import merge_sandbox_config_dicts, require_docker_engine
from evalscope.constants import HubType, Tags
from evalscope.utils.import_utils import is_build_doc
from evalscope.utils.logger import get_logger

from .scorer import question_scorer

logger = get_logger()

# ---------------------------------------------------------------------------
# Prompt — verbatim from inspect_evals/gaia/dataset.py (DEFAULT_INPUT_PROMPT)
# ---------------------------------------------------------------------------

DEFAULT_INPUT_PROMPT = """Please answer the question below. You should:

- Return only your answer, which should be a number, or a short phrase with as few words as possible, or a comma separated list of numbers and/or strings.
- If the answer is a number, return only the number without any units unless specified otherwise.
- If the answer is a string, don't include articles, and don't use abbreviations (e.g. for states).
- If the answer is a comma separated list, apply the above rules to each element in the list.

{file}

Here is the question:

{question}"""

_DEFAULT_DOCKER_IMAGE = 'python:3.11'
_SHARED_FILES_DIR = '/shared_files'
_GAIA_DATASET_ID = 'gaia-benchmark/GAIA'


@register_benchmark(
    BenchmarkMeta(
        name='gaia',
        execution_environments=('docker',),
        pretty_name='GAIA',
        tags=[Tags.AGENT, Tags.REASONING, Tags.MULTI_TURN],
        description="""
## Overview

GAIA (General AI Assistants) is a benchmark of 450+ questions targeting next-generation LLMs with tool use, web browsing and multi-step reasoning. Each question has an unambiguous short answer and is bucketed into one of three difficulty levels.

## Task Description

- **Task Type**: Tool-use Agent (multi-turn)
- **Input**: Natural-language question, optionally with one referenced attachment file (PDF / xlsx / image / audio / ...)
- **Output**: A short final answer (number / short phrase / comma-separated list)
- **Splits**: ``validation`` (answers public) and ``test`` (answers private — evaluation skipped)

## Key Features

- ReAct agent loop with a single ``bash`` tool inside a Docker sandbox (default image ``python:3.11``, includes ``curl`` / ``wget`` / ``git``).
- Attachment files are mounted read-only at ``/shared_files`` inside the sandbox.
- Rule-based scorer ported verbatim from the official GAIA leaderboard (no LLM judge).
- Dataset downloaded from ModelScope (``gaia-benchmark/GAIA``) by default; set ``dataset_hub='huggingface'`` to load from Hugging Face instead.

## Evaluation Notes

- Requires Docker daemon running locally (or a remote sandbox engine via the ms_enclave configuration).
- The agent loop defaults to 50 steps. Use ``NativeAgentConfig.max_steps`` to override it.
- Network is enabled by default because many questions require browsing. Override the image, network, CPU or memory
  settings through ``TaskConfig.sandbox.default_config``.
- Use ``subset_list`` to restrict to specific difficulty levels, e.g. ``['2023_level1']``, ``['2023_level1', '2023_level2']`` or ``['2023_all']`` (default).
- [Usage Documentation](https://evalscope.readthedocs.io/en/latest/third_party/gaia.html)
""",
        dataset_id=_GAIA_DATASET_ID,
        hf_dataset_id='gaia-benchmark/GAIA',
        metric_list=['acc'],
        eval_split='validation',
        subset_list=['2023_level1', '2023_level2', '2023_level3'],
        default_subset='2023_level1',
        prompt_template='{question}',
    )
)
class GaiaAdapter(AgentLoopAdapter):
    """GAIA adapter: ReAct + bash, Docker sandbox, dataset attachments mounted at /shared_files."""

    strategy_name: str = 'react'
    provides_agent_environment = True
    max_steps_default: int = 50

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)

        self._snapshot_dir: Optional[str] = None
        self._host_files_dir: Optional[str] = None

    # ------------------------------------------------------------------
    # Dataset
    # ------------------------------------------------------------------

    def record_to_sample(self, record: Dict[str, Any]) -> Sample:
        file_name = record.get('file_name') or ''
        if file_name:
            file_hint = (
                'The following file is referenced in the question below and you will likely need to use it in '
                f'order to find the correct answer: {_SHARED_FILES_DIR}/{file_name}'
            )
        else:
            file_hint = ''

        input_text = DEFAULT_INPUT_PROMPT.format(file=file_hint, question=record['Question'])

        return Sample(
            input=input_text,
            target=str(record.get('Final answer', '') or ''),
            metadata={
                'task_id': record['task_id'],
                'level': record.get('Level'),
                'file_name': file_name,
                'file_path': record.get('file_path') or '',
                'Annotator Metadata': record.get('Annotator Metadata'),
            },
        )

    def _post_process_samples(self) -> None:
        """Pull the full GAIA snapshot once, then attach the bash tool to every sample."""
        self._ensure_snapshot()

        for subset_samples in self.test_dataset.values():
            for sample in subset_samples:
                existing_tools = list(sample.tools or [])
                if not any(t.name == 'bash' for t in existing_tools):
                    existing_tools.append(BASH_TOOL_INFO)
                sample.tools = existing_tools

        super()._post_process_samples()

    def _ensure_snapshot(self) -> None:
        """Download the GAIA repo snapshot so attachment files are available for mounting."""
        if self._snapshot_dir is not None or is_build_doc():
            return

        logger.info(f'Downloading GAIA snapshot from {self.dataset_hub} (split={self.eval_split})...')
        self._snapshot_dir = DatasetHub(
            data_id_or_path=self.dataset_id,
            data_source=self.dataset_hub,
            revision=self.dataset_revision,
            force_redownload=self.force_redownload,
            cache_dir=self.dataset_dir,
        ).download_snapshot(allow_file_pattern=[f'2023/{self.eval_split}/*'])

        split_dir = os.path.join(self._snapshot_dir, '2023', self.eval_split)
        if not os.path.isdir(split_dir):
            logger.warning(
                f'GAIA attachment directory {split_dir} missing; '
                'samples with file_name will not be able to read their files.'
            )
        self._host_files_dir = split_dir

    # ------------------------------------------------------------------
    # AgentLoop hooks
    # ------------------------------------------------------------------

    def build_strategy(self, sample: Sample) -> AgentStrategy:
        strategy_cls = get_strategy(self.strategy_name)
        return strategy_cls()

    def build_tools(self, sample: Sample) -> Dict[str, Any]:
        return {'bash': run_bash}

    def build_environment(self, sample: Sample) -> Optional[AgentEnvironment]:
        from evalscope.agent.environments.enclave import EnclaveAgentEnvironment

        require_docker_engine(self._task_config)
        volumes: Dict[str, Dict[str, str]] = {}
        filename = (sample.metadata or {}).get('file_name')
        if filename:
            if not self._host_files_dir or Path(filename).name != filename or filename.startswith('metadata.'):
                raise ValueError('Invalid GAIA attachment name or missing attachment directory.')
            source = Path(self._host_files_dir) / filename
            if source.is_symlink() or not source.is_file():
                raise ValueError(f'Unavailable GAIA attachment: {filename}')
            volumes[str(source)] = {'bind': f'{_SHARED_FILES_DIR}/{filename}', 'mode': 'ro'}

        defaults: Dict[str, Any] = {
            'image': _DEFAULT_DOCKER_IMAGE,
            'working_dir': '/workspace',
            'network_enabled': True,
            'env_vars': {
                'PAGER': 'cat',
                'MANPAGER': 'cat',
                'PIP_PROGRESS_BAR': 'off',
                'TQDM_DISABLE': '1',
            },
        }
        sandbox_config = merge_sandbox_config_dicts(defaults, self._task_sandbox_config())
        if volumes:
            sandbox_config['volumes'] = {**sandbox_config.get('volumes', {}), **volumes}

        return EnclaveAgentEnvironment(
            engine='docker',
            **(
                {'manager_config': self._task_config.sandbox.manager_config}
                if self._task_config.sandbox.manager_config.get('base_url')
                else {}
            ),
            sandbox_config=sandbox_config,
            timeout=self._native_command_timeout(),
        )

    # ------------------------------------------------------------------
    # Scoring
    # ------------------------------------------------------------------

    def match_score(
        self,
        original_prediction: str,
        filtered_prediction: str,
        reference: str,
        task_state: TaskState,
    ) -> Score:
        answer = filtered_prediction or ''
        target = reference or ''
        ok, explanation = question_scorer(model_answer=answer, ground_truth=target)
        return Score(
            extracted_prediction=answer,
            prediction=original_prediction,
            value={'acc': 1.0 if ok else 0.0},
            explanation=explanation,
            metadata={'target': target},
        )
