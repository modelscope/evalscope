# Copyright (c) Alibaba, Inc. and its affiliates.

import contextlib
from abc import ABC, abstractmethod
from collections import OrderedDict
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Union

from evalscope.api.dataset import DatasetDict, Sample
from evalscope.api.evaluator import TaskState
from evalscope.api.filter import FilterEnsemble, build_filter_ensemble
from evalscope.api.metric import AggScore, SampleScore
from evalscope.api.mixin import LLMJudgeMixin
from evalscope.api.model import Model
from evalscope.constants import HubType
from evalscope.report import Report
from evalscope.utils.logger import get_logger

if TYPE_CHECKING:
    from evalscope.api.benchmark import BenchmarkMeta
    from evalscope.api.metric.semantics import MetricSelector
    from evalscope.config import TaskConfig

logger = get_logger()


class DataAdapter(LLMJudgeMixin, ABC):
    """
    Data Adapter for the benchmark.
    """

    aggregate_empty_scores: bool = False
    """Run official denominator-based aggregation even when every prediction is unavailable."""

    answer_parser_version: Optional[str] = None
    """Version of shared answer extraction semantics used by this adapter, if any."""

    def __init__(self, benchmark_meta: 'BenchmarkMeta', task_config: Optional['TaskConfig'] = None):
        self._benchmark_meta = benchmark_meta
        self._task_config = task_config

        super().__init__(benchmark_meta=benchmark_meta, task_config=task_config)

        self.reformat_subset = False
        """Whether to reformat the subset data with subset key"""

        self.split_as_subset = False
        """Whether to use the split name as the dataset subsets"""

        self.use_batch_scoring = False
        """Whether to use batch scoring for metrics that support it, need to be enabled in the benchmark as well"""

        self.save_metadata = True
        """Whether to save metadata in the review result"""

        self.add_overall_metric = True
        """Whether to add overall metric in the report"""

        self.category_map = {}
        """Category map for the benchmark"""

        self.current_subset_name = ''
        """Subset name when loading datasets"""

        # dataset
        self.test_dataset: Optional[DatasetDict] = None
        """Dataset to be evaluated"""

        self.fewshot_dataset: Optional[DatasetDict] = None
        """Dataset for few-shot evaluation"""

        # filters
        self._filter_ensemble: Optional[OrderedDict] = None

        self._validate_few_shot_config()

    def _validate_few_shot_config(self) -> None:
        """Reject unsupported few-shot requests before any dataset I/O."""
        if self.few_shot_num == 0:
            return
        if self.few_shot_mode == 'disabled' or (self.few_shot_mode == 'auto' and self.train_split is None):
            raise ValueError(f'Benchmark {self.name!r} does not support few-shot evaluation; set few_shot_num=0.')
        allowed_counts = self.allowed_few_shot_nums
        if allowed_counts is not None and self.few_shot_num not in allowed_counts:
            allowed = ', '.join(str(count) for count in allowed_counts)
            raise ValueError(
                f'Benchmark {self.name!r} supports few_shot_num values: {allowed}; got {self.few_shot_num}.'
            )

    def to_dict(self) -> Dict[str, Any]:
        """Convert the benchmark metadata to a dictionary."""
        return self._benchmark_meta.to_string_dict()

    def validate_choice_config(self) -> None:
        """Reject Choice evaluation unless an adapter implements its conversion."""
        raise ValueError(f'Benchmark {self.name!r} has no audited text Choice conversion.')

    @property
    def benchmark_meta(self) -> 'BenchmarkMeta':
        """Return the resolved benchmark metadata used by this adapter."""
        return self._benchmark_meta

    def evaluation_dependencies(self) -> Dict[str, 'DataAdapter']:
        """Return member adapters whose semantics contribute to this benchmark's cache identity.

        Composite adapters may load their data here to discover the members actually used by the run.
        Ordinary benchmarks have no dependencies and do not load data during identity resolution.
        """
        return {}

    def effective_dataset_source(self, task_config: 'TaskConfig') -> tuple:
        """Return the ``(dataset_id, hub, revision)`` this adapter actually loads with.

        The default mirrors the standard resolution used by the shared loaders:
        the declared dataset source resolved against the configured hub.
        Adapters that reroute a specific source to a different hub or pinned
        revision (for example a benchmark whose default mirror only exists on
        Hugging Face) must override this together with their loading path, so
        the persisted spec and cache fingerprints match the actual load.
        """
        source = self._benchmark_meta.dataset_source
        return (
            source.resolve_dataset_id(task_config.dataset_hub),
            task_config.dataset_hub,
            source.resolve_revision(task_config.dataset_hub),
        )

    @abstractmethod
    def load_dataset(self) -> DatasetDict:
        pass

    @abstractmethod
    def run_inference(self, model: Model, sample: Sample, output_dir: str, **kwargs) -> TaskState:
        pass

    @abstractmethod
    def calculate_metrics(self, task_state: TaskState) -> SampleScore:
        pass

    @abstractmethod
    def batch_calculate_metrics(
        self, task_states: List[TaskState], sample_scores: List[SampleScore]
    ) -> List[SampleScore]:
        """Batch calculate metrics for a list of task states. Need to update sample_scores in place."""
        pass

    @abstractmethod
    def aggregate_scores(self, sample_scores: List[SampleScore]) -> List[AggScore]:
        pass

    def aggregate_subset(self, subset: str, sample_scores: List[SampleScore]) -> List[AggScore]:
        """Aggregate a named subset; override when grading also needs its complete task list."""
        return self.aggregate_scores(sample_scores)

    @abstractmethod
    def generate_report(self, scores: Dict[str, List[AggScore]], model_name: str, output_dir: str, **kwargs) -> Report:
        """
        Generate a report based on the evaluation results.
        """
        pass

    @abstractmethod
    def finalize(self, *args, **kwargs) -> None:
        """Finalize the evaluation process."""
        pass

    @property
    def name(self) -> str:
        """
        Return the unique name of the benchmark.
        """
        return self._benchmark_meta.name

    @property
    def dataset_id(self) -> str:
        """
        Return the dataset ID or path to the benchmark, resolved against the
        configured dataset hub. When the hub is Hugging Face and the benchmark
        declares an ``hf_dataset_id``, that ID is used instead of the
        ModelScope dataset ID.
        """
        meta = self._benchmark_meta
        source = meta.dataset_source
        if self.dataset_hub == HubType.HUGGINGFACE and not meta.hf_dataset_id and not source.is_local:
            logger.warning(
                f'Benchmark {meta.name} has no hf_dataset_id mapping; '
                f'falling back to the ModelScope dataset id {meta.dataset_id!r} on the Hugging Face hub.'
            )
        return source.resolve_dataset_id(self.dataset_hub)

    @property
    def output_types(self) -> Optional[List[str]]:
        """
        Return the output types of the benchmark.
        """
        return self._benchmark_meta.output_types

    @property
    def limit(self) -> Optional[Union[int, float]]:
        """
        Return the limit for the benchmark.
        """
        return self._task_config.limit

    @property
    def repeats(self) -> int:
        """
        Return the number of repeats for each sample in the benchmark.
        """
        return self._task_config.repeats

    @property
    def dataset_hub(self) -> str:
        """
        Return the dataset hub type for the benchmark.
        """
        if self._task_config is None:
            return HubType.MODELSCOPE
        return self._task_config.dataset_hub

    @dataset_hub.setter
    def dataset_hub(self, value: str):
        """
        Set the dataset hub type for the benchmark.
        """
        self._task_config.dataset_hub = value

    @property
    def dataset_revision(self) -> Optional[str]:
        """Return the resolved revision of the remote dataset source."""
        return self._benchmark_meta.dataset_source.resolve_revision(self.dataset_hub)

    @property
    def eval_type(self) -> str:
        """
        Return the evaluation type for the benchmark.
        """
        return self._task_config.eval_type

    @property
    def subset_list(self) -> List[str]:
        """
        Return the subset list of the benchmark.
        """
        return self._benchmark_meta.subset_list

    @subset_list.setter
    def subset_list(self, value: List[str]):
        """
        Set the subset list of the benchmark.
        """
        self._benchmark_meta.subset_list = value

    @property
    def metric_list(self) -> List[Union[str, Dict[str, Any]]]:
        """
        Return the metric list of the benchmark.
        """
        return self._benchmark_meta.metric_list

    @property
    def primary_metric(self) -> Optional['MetricSelector']:
        """
        Return the structured selector declared as this benchmark's primary metric.

        ``None`` for single-metric benchmarks, whose only metric is implicitly primary.
        """
        return self._benchmark_meta.primary_metric

    @property
    def default_subset(self) -> str:
        """
        Return the default subset of the benchmark.
        """
        return self._benchmark_meta.default_subset

    @default_subset.setter
    def default_subset(self, value: str):
        """
        Set the default subset of the benchmark.
        """
        self._benchmark_meta.default_subset = value

    @property
    def few_shot_num(self) -> int:
        """
        Return the few shot number of the benchmark.
        """
        return self._benchmark_meta.few_shot_num

    @few_shot_num.setter
    def few_shot_num(self, value: int):
        """
        Set the few shot number of the benchmark.
        """
        self._benchmark_meta.few_shot_num = value

    @property
    def few_shot_mode(self) -> str:
        """Return the benchmark's few-shot capability mode."""
        return self._benchmark_meta.few_shot_mode

    @property
    def allowed_few_shot_nums(self) -> Optional[tuple[int, ...]]:
        """Return the explicitly allowed few-shot counts, if bounded."""
        return self._benchmark_meta.allowed_few_shot_nums

    @property
    def few_shot_random(self) -> bool:
        """
        Return whether few shot is random for the benchmark.
        """
        return self._benchmark_meta.few_shot_random

    @property
    def train_split(self) -> Optional[str]:
        """
        Return the train split of the benchmark.
        """
        return self._benchmark_meta.train_split

    @train_split.setter
    def train_split(self, value: str):
        """
        Set the train split of the benchmark.
        """
        self._benchmark_meta.train_split = value

    @property
    def eval_split(self) -> Optional[str]:
        """
        Return the eval split of the benchmark.
        """
        return self._benchmark_meta.eval_split

    @eval_split.setter
    def eval_split(self, value: str):
        """
        Set the eval split of the benchmark.
        """
        self._benchmark_meta.eval_split = value

    @property
    def prompt_template(self) -> Optional[str]:
        """
        Return the prompt template of the benchmark.
        """
        return self._benchmark_meta.prompt_template

    @prompt_template.setter
    def prompt_template(self, value: str):
        """
        Set the prompt template of the benchmark.
        """
        self._benchmark_meta.prompt_template = value

    @property
    def system_prompt(self) -> Optional[str]:
        """
        Return the system prompt of the benchmark.
        """
        return self._benchmark_meta.system_prompt

    @system_prompt.setter
    def system_prompt(self, value: str):
        """
        Set the system prompt of the benchmark.
        """
        self._benchmark_meta.system_prompt = value

    @property
    def query_template(self) -> Optional[str]:
        """
        Return the query template of the benchmark.
        """
        return self._benchmark_meta.query_template

    @property
    def few_shot_prompt_template(self) -> Optional[str]:
        """
        Return the few-shot prompt template of the benchmark.
        """
        return self._benchmark_meta.few_shot_prompt_template

    @property
    def pretty_name(self) -> Optional[str]:
        """
        Return the pretty name of the benchmark.
        """
        return self._benchmark_meta.pretty_name

    @property
    def description(self) -> Optional[str]:
        """
        Return the description of the benchmark.
        """
        return self._benchmark_meta.description

    @property
    def tags(self) -> Optional[List[str]]:
        """
        Return the tags of the benchmark.
        """
        return self._benchmark_meta.tags

    @property
    def filters(self) -> Optional[OrderedDict]:
        """
        Return the filters of the benchmark.
        """
        return self._benchmark_meta.filters

    @property
    def filter_ensemble(self) -> Optional[FilterEnsemble]:
        """
        Return the filter ensemble of the benchmark.
        """
        if self._filter_ensemble is None:
            if self.filters:
                self._filter_ensemble = build_filter_ensemble(filters=self.filters)
        return self._filter_ensemble

    @property
    def aggregation(self) -> str:
        """
        Return the aggregation function for the metrics.
        """
        return self._benchmark_meta.aggregation

    @property
    def extra_params(self) -> Optional[Dict]:
        """
        Return the extra parameters of the benchmark.
        """
        return self._benchmark_meta.get_extra_params()

    @property
    def seed(self) -> Optional[int]:
        """
        Return the seed for the benchmark.
        """
        return self._task_config.seed

    @property
    def dataset_dir(self) -> str:
        """
        Return the dataset directory for the benchmark.
        """
        return self._task_config.dataset_dir

    @property
    def shuffle(self) -> bool:
        """
        Return whether to shuffle the dataset before evaluation.
        """
        return self._benchmark_meta.shuffle

    @shuffle.setter
    def shuffle(self, value: bool):
        """
        Set whether to shuffle the dataset before evaluation.
        """
        self._benchmark_meta.shuffle = value

    @property
    def shuffle_choices(self) -> bool:
        """
        Return whether to shuffle the choices in multiple-choice datasets.
        """
        return self._benchmark_meta.shuffle_choices

    @shuffle_choices.setter
    def shuffle_choices(self, value: bool):
        """
        Set whether to shuffle the choices in multiple-choice datasets.
        """
        self._benchmark_meta.shuffle_choices = value

    @property
    def force_redownload(self) -> bool:
        """
        Return whether to force redownload the dataset from remote source.
        """
        return self._benchmark_meta.force_redownload

    @force_redownload.setter
    def force_redownload(self, value: bool):
        """
        Set whether to force redownload the dataset from remote source.
        """
        self._benchmark_meta.force_redownload = value

    @property
    def review_timeout(self) -> Optional[float]:
        """
        Return the timeout for the review process.
        """
        return self._benchmark_meta.review_timeout

    @review_timeout.setter
    def review_timeout(self, value: float):
        """
        Set the timeout for the review process.
        """
        self._benchmark_meta.review_timeout = value

    @property
    def sandbox_config(self) -> Dict[str, Any]:
        """
        Return the sandbox configuration for the benchmark.
        """
        return self._benchmark_meta.sandbox_config

    @sandbox_config.setter
    def sandbox_config(self, value: Dict[str, Any]):
        """
        Set the sandbox configuration for the benchmark.
        """
        self._benchmark_meta.sandbox_config = value

    @property
    def output_dir(self) -> str:
        """
        Return the output directory for the benchmark.
        """
        return self._task_config.work_dir if self._task_config else './outputs'

    @contextlib.contextmanager
    def _temporary_attribute(self, attr_name: str, new_value):
        """
        Set a temporary value for an attribute and restore the original value after the context block.

        Args:
            attr_name: The name of the attribute to temporarily set.
            new_value: The new value to set for the attribute.
        """
        had_attr = hasattr(self, attr_name)
        original_value = getattr(self, attr_name, None) if had_attr else None

        setattr(self, attr_name, new_value)
        try:
            yield
        finally:
            if had_attr:
                setattr(self, attr_name, original_value)
            else:
                delattr(self, attr_name)
