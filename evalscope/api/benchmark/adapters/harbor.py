"""Shared execution for benchmarks with Harbor task descriptors and upstream verifiers."""

import os
from pathlib import Path
from typing import Any, List, Optional, Tuple

from evalscope.agent.harbor.config import configure_trial
from evalscope.api.agent import AgentTrace
from evalscope.api.dataset import DatasetDict, Sample, build_dataset_from_records
from evalscope.api.evaluator import InferenceResult
from evalscope.api.messages import ChatMessage
from evalscope.api.model import Model
from evalscope.constants import DEFAULT_EVALSCOPE_CACHE_DIR
from evalscope.utils.asyncio_runtime import AsyncioLoopRunner
from evalscope.utils.logger import get_logger

from .agent_adapter import AgentAdapter

logger = get_logger()


def _phase_timeout_options(
    timeout_sec: Optional[float], timeout_multiplier: Optional[float], phase: str
) -> Tuple[Optional[float], Optional[float]]:
    if timeout_sec is not None and timeout_multiplier is not None:
        raise ValueError(f'{phase}_timeout_sec cannot be combined with {phase}_timeout_multiplier.')
    if timeout_sec is not None:
        if timeout_sec <= 0:
            raise ValueError(f'{phase}_timeout_sec must be positive.')
        return float(timeout_sec), 1.0
    if timeout_multiplier is not None and timeout_multiplier <= 0:
        raise ValueError(f'{phase}_timeout_multiplier must be positive.')
    return None, timeout_multiplier


class HarborAdapter(AgentAdapter):
    """Share dataset and trial lifecycle. Concrete benchmarks own compatibility and reward semantics."""

    manages_trial = True
    hub_dataset_name: str = ''
    _suppress_doc_sample_example = True
    _suppress_doc_prompt_statistics = True

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.environment_type = self.extra_params.get('environment_type', 'docker')
        self.agent_name = self.extra_params.get('agent_name', 'terminus-2')
        configure_trial(self)
        self.timeout_multiplier = self.extra_params.get('timeout_multiplier', 1.0)
        self.agent_timeout_sec, self.agent_timeout_multiplier = _phase_timeout_options(
            self.extra_params.get('agent_timeout_sec'), self.extra_params.get('agent_timeout_multiplier'), 'agent'
        )
        self.verifier_timeout_sec, self.verifier_timeout_multiplier = _phase_timeout_options(
            self.extra_params.get('verifier_timeout_sec'),
            self.extra_params.get('verifier_timeout_multiplier'),
            'verifier',
        )
        self.max_turns = self.extra_params.get('max_turns', 200)
        self.environment_kwargs = self.extra_params.get('environment_kwargs', {})

    def _check_environment(self) -> None:
        """Optional preflight for benchmark-specific environment requirements."""

    @staticmethod
    def _llm_factory() -> Any:
        from evalscope.agent.harbor.llm import HarborLLM

        return HarborLLM

    def _build_dataset_config(self) -> Any:
        """Return the Harbor dataset config this benchmark loads its tasks from."""
        from harbor.models.job.config import DatasetConfig

        if self.dataset_id and Path(self.dataset_id).is_dir():
            return DatasetConfig(path=Path(self.dataset_id), task_names=self.extra_params.get('task_names'))
        return DatasetConfig(
            name=self.hub_dataset_name,
            ref=self.benchmark_meta.dataset_revision,
            task_names=self.extra_params.get('task_names'),
            overwrite=self.force_redownload,
            download_dir=Path(os.path.join(DEFAULT_EVALSCOPE_CACHE_DIR, self.name)),
        )

    def _dataset_location(self) -> str:
        """Return the location recorded for loaded samples."""
        return self.hub_dataset_name

    def load(self) -> tuple[DatasetDict, None]:
        """Load the configured task collection without materializing a separate execution sandbox."""
        self._check_environment()

        logger.info(f'Loading dataset for {self.pretty_name} from {self._dataset_location()}...')
        task_configs = AsyncioLoopRunner.run(self._build_dataset_config().get_task_configs())

        datasets = {}
        dataset = build_dataset_from_records(
            records=[tc.model_dump(mode='json') for tc in task_configs],
            sample_fields=self.record_to_sample,
            name=self.eval_split,
            location=self._dataset_location(),
            limit=self.limit,
            repeats=self.repeats,
            shuffle=self.shuffle,
            seed=self.seed,
        )

        datasets[self.eval_split] = dataset

        test_dataset = DatasetDict(datasets)
        return test_dataset, None

    def record_to_sample(self, record: dict) -> Sample:
        """Preserve the upstream task descriptor for trial creation."""
        return Sample(input='', metadata=record)

    def _on_inference(self, model: Model, sample: Sample) -> InferenceResult:
        from evalscope.agent.harbor.runtime import TrialOptions, run_trial

        options = TrialOptions(
            task=self._task_config,
            runner_config=self.runner_config,
            benchmark=self.name,
            environment_type=self.environment_type,
            environment_kwargs=self.environment_kwargs,
            agent_name=self.agent_name,
            max_turns=self.max_turns,
            output_dir=self.output_dir,
            timeout_multiplier=self.timeout_multiplier,
            agent_timeout_sec=self.agent_timeout_sec,
            verifier_timeout_sec=self.verifier_timeout_sec,
            agent_timeout_multiplier=self.agent_timeout_multiplier,
            verifier_timeout_multiplier=self.verifier_timeout_multiplier,
        )
        return run_trial(options, model, sample, self._llm_factory())

    def _load_harbor_trace(
        self, result_dict: dict, perf_metrics: Optional[List[Any]] = None
    ) -> Tuple[Optional[AgentTrace], Optional[List[ChatMessage]]]:
        from evalscope.agent.harbor.runtime import load_harbor_trace

        return load_harbor_trace(self.environment_type, result_dict, perf_metrics)
