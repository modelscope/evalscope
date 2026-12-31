# Copyright (c) Alibaba, Inc. and its affiliates.
"""
Default evaluator implementation for running benchmark evaluations.

This module provides the DefaultEvaluator class which orchestrates the entire
evaluation process including data loading, model inference, metric calculation,
and report generation.
"""

import json
import os
import threading
import traceback
from collections import defaultdict
from dataclasses import dataclass
from typing import TYPE_CHECKING, Dict, List, Optional, Tuple

from evalscope.api.dataset import Dataset, Sample
from evalscope.api.evaluator import CacheManager, Evaluator, TaskState
from evalscope.api.judge import summarize_judge_runs
from evalscope.api.metric import AggScore, SampleScore
from evalscope.api.registry import register_evaluator
from evalscope.constants import HEARTBEAT_INTERVAL_SEC, ScoreStatus
from evalscope.evaluator.batch_reviewer import BatchReviewer
from evalscope.evaluator.execution_tracker import ExecutionTracker
from evalscope.evaluator.perf_collector import PerfCollector
from evalscope.report import ExecutionSummary, Report, gen_perf_table, gen_table
from evalscope.utils.function_utils import run_in_threads_with_progress
from evalscope.utils.logger import get_logger

if TYPE_CHECKING:
    from evalscope.api.benchmark import DataAdapter
    from evalscope.api.model import Model
    from evalscope.config import TaskConfig
    from evalscope.utils.io_utils import OutputsStructure

logger = get_logger()

_ERROR_BODY_LIMIT = 500


def _format_exception_detail(exc: Exception) -> str:
    """Return HTTP status, error body and request id for an API exception.

    ``APIStatusError.__str__`` only carries the provider message (e.g.
    ``Error code: 400 - unknown error``); the response body (which may hold the
    provider's error ``type`` and ``request_id``) and headers remain on the
    exception. Append them to the sample-failure log so gateway errors can be
    diagnosed without patching the HTTP client.

    The helper is duck-typed (``getattr``) so this module does not need to
    import a provider SDK, and returns an empty string for exceptions that
    carry none of these attributes.
    """
    status_code = getattr(exc, 'status_code', None)
    body = getattr(exc, 'body', None)
    response = getattr(exc, 'response', None)

    request_id = getattr(exc, 'request_id', None)
    if not request_id and isinstance(body, dict):
        request_id = body.get('request_id')
    if not request_id and response is not None:
        headers = getattr(response, 'headers', None)
        if headers is not None:
            request_id = headers.get('x-request-id') or headers.get('request-id')
    if not request_id and response is not None:
        # Newer OpenAI SDKs unwrap the JSON envelope into ``exc.body`` (the inner
        # ``error`` object), so the top-level ``request_id`` survives only in the
        # raw response payload.
        try:
            envelope = response.json()
        except (AttributeError, RuntimeError, TypeError, ValueError):
            envelope = None
        if isinstance(envelope, dict):
            value = envelope.get('request_id')
            if isinstance(value, str):
                request_id = value

    parts: List[str] = []
    if status_code is not None:
        parts.append(f'status={status_code}')
    if body is not None:
        # OpenAI-style bodies wrap the useful fields under ``error``; keep only
        # that subtree so a large or echoed payload cannot flood the log.
        if isinstance(body, dict) and 'error' in body:
            body = body['error']
        try:
            body_text = json.dumps(body, ensure_ascii=False)
        except (TypeError, ValueError):
            body_text = str(body)
        parts.append(f'body={body_text[:_ERROR_BODY_LIMIT]}')
    if request_id:
        parts.append(f'request_id={request_id}')
    return f' [{" ".join(parts)}]' if parts else ''


@dataclass
class _WorkItem:
    """
    A work item for the unified evaluation pool.

    Represents a single unit of work in the evaluation pipeline:
    - If ``task_state`` is None: run full predict + review for ``sample``.
    - If ``task_state`` is provided: prediction is already cached; run review only.
    """

    subset: str
    """Subset this item belongs to."""

    sample: Optional[Sample] = None
    """Sample to predict. Set when prediction is required."""

    task_state: Optional[TaskState] = None
    """Cached task state. Set when only review is required."""

    prediction_persisted: bool = False
    """Whether a newly generated prediction was durably written before review began."""

    @property
    def needs_predict(self) -> bool:
        """True when prediction has not yet been computed."""
        return self.task_state is None


@dataclass
class _PoolContext:
    """
    Carries state from :meth:`~DefaultEvaluator._collect_work_items` through
    the evaluation phases, acting as the shared data contract between phases.

    Attributes:
        work_items: Work items to process in the unified pool.
        cached_scores_by_subset: Fully cached (predict + review) scores per subset.
        review_pending_by_subset: TaskStates whose prediction is cached but review
            is still needed; populated only for ``use_batch_scoring`` benchmarks.
        model_prediction_dir: Shared parent directory for prediction JSONL files.
        total_cached: Number of samples already fully cached (skipped in pool).
    """

    work_items: List[_WorkItem]
    cached_scores_by_subset: Dict[str, List[SampleScore]]
    review_pending_by_subset: Dict[str, List[TaskState]]
    model_prediction_dir: str
    total_cached: int

    @property
    def grand_total(self) -> int:
        """Total sample count across all subsets: cached + work-pool items."""
        return self.total_cached + len(self.work_items)


@register_evaluator('default')
class DefaultEvaluator(Evaluator):
    """
    Default Evaluator for running evaluations on benchmarks.

    This evaluator handles the complete evaluation pipeline:
    1. Loading datasets from all subsets
    2. Flattening all subsets into a single unified work pool
    3. Running model inference and metric calculation atomically per sample
    4. Writing results to per-subset JSONL cache as each sample completes
    5. Aggregating scores and generating the final report

    Args:
        benchmark: The data adapter for loading and processing data.
        model: The model to be evaluated.
        outputs: The output structure for saving evaluation results.
        task_config: The task configuration.
    """

    def __init__(
        self,
        benchmark: 'DataAdapter',
        model: 'Model',
        outputs: 'OutputsStructure',
        task_config: 'TaskConfig',
    ):
        # Store core components needed for evaluation
        self.benchmark = benchmark
        self.model = model
        self.outputs = outputs
        self.task_config = task_config

        # Extract frequently used identifiers
        self.benchmark_name = benchmark.name
        """Name of the benchmark being evaluated."""

        self.model_name = task_config.model_id
        """ID of the model being evaluated."""

        self.use_cache = task_config.use_cache
        """Whether to use cache for predictions."""

        # Initialize cache manager for storing and retrieving cached results
        self.cache_manager = CacheManager(
            outputs=outputs,
            model_name=self.model_name,
            benchmark_name=self.benchmark_name,
        )

        # Initialize batch reviewer for benchmarks that use batch scoring
        self.batch_reviewer = BatchReviewer(
            benchmark=benchmark,
            cache_manager=self.cache_manager,
            task_config=task_config,
        )

        # Initialize PerfCollector for collecting per-request performance metrics
        self.perf_collector = PerfCollector()
        self._prediction_cache_lock = threading.Lock()
        self._sample_scores_by_subset: Dict[str, List[SampleScore]] = {}
        self._execution_tracker = ExecutionTracker()
        self._perf_request_count = 0
        self._perf_metric_count = 0

    def eval(self) -> Report:
        """
        Run the complete evaluation process.

        All subsets are merged into a **single unified work pool** so slow
        samples in one subset never block samples in another.  Each sample is
        predicted and reviewed atomically; results are persisted to per-subset
        JSONL caches as they complete.

        Returns:
            Report: The complete evaluation report.
        """
        try:
            if self.task_config.limit == 0:
                logger.warning(f'Zero sample limit for {self.benchmark_name}. Skipping.')
                return {}

            logger.info(f'Start loading benchmark dataset: {self.benchmark_name}')
            loaded_datasets = self.benchmark.load_dataset()
            dataset_dict = {k: v for k, v in loaded_datasets.items() if len(v) > 0}

            if not dataset_dict:
                logger.warning(f'No samples found in any subset of {self.benchmark_name}. Skipping.')
                return {}

            # Empty subsets must not retain scores from before this benchmark's review rerun.
            if self.use_cache and self.task_config.rerun_review:
                for subset in loaded_datasets.keys() - dataset_dict.keys():
                    self.cache_manager.delete_review_cache(subset)

            subset_list = list(dataset_dict.keys())

            # Report the resolved sample total up front. `--limit` applies per subset,
            # so on multi-subset datasets the total can be much larger than expected.
            num_subsets = len(dataset_dict)
            total_items = sum(len(v) for v in dataset_dict.values())
            subset_word = 'subset' if num_subsets == 1 else 'subsets'
            limit = self.task_config.limit
            if limit is not None:
                logger.warning(
                    f'{self.benchmark_name}: {total_items} samples to evaluate '
                    f'({num_subsets} {subset_word}, --limit={limit} per subset). '
                    f'Remove `--limit` for a formal evaluation.'
                )
            else:
                logger.info(f'{self.benchmark_name}: {total_items} samples to evaluate ({num_subsets} {subset_word})')
            logger.info(f'Subsets of {self.benchmark_name}: {subset_list}')

            # Phase 1 – build unified work pool from all subsets
            context = self._collect_work_items(dataset_dict)
            # Report the cache split when resuming: items still needing prediction vs. the
            # rest loaded from cache. Derived from `total_items` so it stays accurate for
            # batch-scoring benchmarks too (their review-pending items skip `grand_total`).
            to_run = sum(1 for item in context.work_items if item.needs_predict)
            if to_run < total_items:
                logger.info(
                    f'{self.benchmark_name}: resuming from cache — {total_items - to_run} cached, '
                    f'{to_run} to run ({total_items} total).'
                )

            # Phase 2 – execute unified thread pool (single progress bar)
            results_by_subset = self._run_pool(context)
            logger.info(f'{self.benchmark_name}: predictions complete, aggregating scores...')

            # Phase 3 – aggregate scores per subset (batch review happens here too)
            agg_score_dict = self._aggregate_scores(dataset_dict, context, results_by_subset)
            self.cache_manager.commit_review_reruns()
            execution_summary = self._execution_tracker.summarize(dataset_dict, self._sample_scores_by_subset)

            # Phase 4 – generate report
            if not agg_score_dict:
                logger.warning(
                    f'No valid scores generated for {self.benchmark_name} '
                    '(all samples filtered or failed). Writing an incomplete no-score report.'
                )
            else:
                logger.info('Generating report...')
            report = self.get_report(agg_score_dict, execution_summary)

            if execution_summary.incomplete:
                logger.warning(
                    f'{self.benchmark_name}: score computed from {execution_summary.succeeded}/'
                    f'{execution_summary.requested} successful samples; {execution_summary.errored} errored.'
                )

            logger.info(f'Benchmark {self.benchmark_name} evaluation finished.')
            return report
        except Exception:
            self.cache_manager.discard_review_reruns()
            raise
        finally:
            self.finalize()

    # ------------------------------------------------------------------ #
    # Phase helpers                                                        #
    # ------------------------------------------------------------------ #

    def _collect_work_items(self, dataset_dict: Dict[str, Dataset]) -> _PoolContext:
        """
        Phase 1 – classify every sample across all subsets into a work tier.

        Each sample falls into exactly one of three tiers:

        1. **Fully cached** (predict + review on disk) → skipped; its score is
           stored in ``cached_scores_by_subset``.
        2. **Predict cached, review pending** → review-only :class:`_WorkItem`
           (or placed in ``review_pending_by_subset`` for batch-scoring).
        3. **Uncached** → full predict + review :class:`_WorkItem`.

        Args:
            dataset_dict: Mapping of subset name → dataset.

        Returns:
            A :class:`_PoolContext` ready for :meth:`_run_pool` and
            :meth:`_aggregate_scores`.
        """
        work_items: List[_WorkItem] = []
        cached_scores_by_subset: Dict[str, List[SampleScore]] = defaultdict(list)
        review_pending_by_subset: Dict[str, List[TaskState]] = defaultdict(list)

        for subset, dataset in dataset_dict.items():
            cached_pred_states, remaining_dataset = (
                self.cache_manager.filter_prediction_cache(subset, dataset) if self.use_cache else ([], dataset)
            )

            # Older forced reviews could overwrite the snapshot while retaining another CLI's predictions.
            framework = getattr(self.task_config.agent_config, 'framework', None)
            if (
                framework
                and not framework.startswith('harbor:')
                and any(
                    state.agent_trace and state.agent_trace.framework and state.agent_trace.framework != framework
                    for state in cached_pred_states
                )
            ):
                raise ValueError('Cached predictions belong to another agent. Start a new run without use_cache.')

            if self.benchmark.use_batch_scoring:
                # Prediction runs in the pool; review is deferred until all
                # task_states for this subset are available (after pool).
                for sample in remaining_dataset:
                    work_items.append(_WorkItem(subset=subset, sample=sample))

                if self.use_cache and not self.task_config.rerun_review:
                    cached_scores, need_review = self.cache_manager.filter_review_cache(subset, cached_pred_states)
                    cached_scores_by_subset[subset].extend(cached_scores)
                    review_pending_by_subset[subset].extend(need_review)
                else:
                    self.cache_manager.delete_review_cache(subset)
                    review_pending_by_subset[subset].extend(cached_pred_states)

            else:
                # Predict + review happen atomically per sample inside the pool.
                if self.use_cache and not self.task_config.rerun_review:
                    cached_scores, need_review = self.cache_manager.filter_review_cache(subset, cached_pred_states)
                    cached_scores_by_subset[subset].extend(cached_scores)
                    for ts in need_review:  # Tier 2: review-only items
                        work_items.append(_WorkItem(subset=subset, task_state=ts))
                else:
                    self.cache_manager.delete_review_cache(subset)
                    for ts in cached_pred_states:  # Prediction cached, review cleared
                        work_items.append(_WorkItem(subset=subset, task_state=ts))

                for sample in remaining_dataset:  # Tier 3: full predict+review
                    work_items.append(_WorkItem(subset=subset, sample=sample))

        model_prediction_dir = os.path.dirname(self.cache_manager.get_prediction_cache_path(next(iter(dataset_dict))))
        total_cached = sum(len(v) for v in cached_scores_by_subset.values())

        return _PoolContext(
            work_items=work_items,
            cached_scores_by_subset=cached_scores_by_subset,
            review_pending_by_subset=review_pending_by_subset,
            model_prediction_dir=model_prediction_dir,
            total_cached=total_cached,
        )

    def _run_pool(self, context: _PoolContext) -> Dict[str, List[Tuple[TaskState, Optional[SampleScore]]]]:
        """
        Phase 2 – execute the unified work pool under a single progress bar.

        Each item is processed by :meth:`_process_work_item`; results are
        immediately persisted by :meth:`_persist_result` and accumulated
        into a per-subset bucket for downstream aggregation.

        Args:
            context: Pool context produced by :meth:`_collect_work_items`.

        Returns:
            Mapping of subset name → ``(task_state, sample_score)`` pairs in
            completion order.  ``sample_score`` is ``None`` for batch-scoring
            benchmarks (review is deferred to :meth:`_aggregate_scores`).
        """
        results_by_subset: Dict[str, List[Tuple[TaskState, Optional[SampleScore]]]] = defaultdict(list)

        def worker(item: _WorkItem) -> Tuple[TaskState, Optional[SampleScore]]:
            return self._process_work_item(item, context.model_prediction_dir)

        def on_result(item: _WorkItem, result: Tuple[TaskState, Optional[SampleScore]]) -> None:
            self._persist_result(item, *result)
            results_by_subset[item.subset].append(result)

        def on_error(item: _WorkItem, exc: Exception) -> None:
            tb_str = traceback.format_exc()
            logger.error(
                f'Processing item in subset={item.subset!r} failed: {exc}{_format_exception_detail(exc)}\n'
                f'Traceback:\n{tb_str}'
            )
            if self.task_config.ignore_errors:
                self._execution_tracker.record_error(item.subset)
                logger.warning('Error ignored, continuing with next sample.')
                return
            raise exc

        run_in_threads_with_progress(
            context.work_items,
            worker,
            desc=f'Evaluating[{self.benchmark_name}]',
            max_workers=self.task_config.eval_batch_size,
            log_interval=HEARTBEAT_INTERVAL_SEC,
            on_result=on_result,
            on_error=on_error,
            skip_failed=True,
            initial=context.total_cached,
            total=context.grand_total,
        )
        return results_by_subset

    def _process_work_item(self, item: _WorkItem, model_prediction_dir: str) -> Tuple[TaskState, Optional[SampleScore]]:
        """
        Process a single work item: predict (if needed) then review.

        Called concurrently inside the thread pool by :meth:`_run_pool`.
        Override this method to inject custom logic around inference or scoring.

        Args:
            item: The work item to process.
            model_prediction_dir: Directory for storing prediction output files.

        Returns:
            ``(task_state, sample_score)`` where ``sample_score`` is ``None``
            for batch-scoring benchmarks (review deferred).
        """
        task_state = self._predict_sample(item.sample, model_prediction_dir) if item.needs_predict else item.task_state
        if item.needs_predict:
            # A review can fail independently of inference. Persist prediction first so offline
            # re-review never has to regenerate an already completed answer.
            with self._prediction_cache_lock:
                self.cache_manager.save_prediction_cache(item.subset, task_state, self.benchmark.save_metadata)
            item.prediction_persisted = True
        sample_score = None if self.benchmark.use_batch_scoring else self._review_task_state(task_state)
        return task_state, sample_score

    def _persist_result(
        self,
        item: _WorkItem,
        task_state: TaskState,
        sample_score: Optional[SampleScore],
    ) -> None:
        """
        Persist a completed item’s results to the on-disk cache.

        Called in the **main thread** by :meth:`_run_pool` immediately after
        each item completes (no concurrent writes).  Override to add custom
        persistence logic.

        Args:
            item: The originating work item.
            task_state: The completed task state (prediction output).
            sample_score: The review score, or ``None`` for batch-scoring.
        """
        if item.needs_predict and not item.prediction_persisted:
            model_result = self.cache_manager.save_prediction_cache(
                item.subset, task_state, self.benchmark.save_metadata
            )
            logger.debug(f'Model result: \n{model_result.pretty_print()}')

        if sample_score is not None:
            review_result = self.cache_manager.save_review_cache(
                subset=item.subset,
                task_state=task_state,
                sample_score=sample_score,
                save_metadata=self.benchmark.save_metadata,
            )
            logger.debug(f'Review result: \n{review_result.pretty_print()}')

        if self.task_config.collect_perf and item.needs_predict:
            self._record_perf(task_state)

    def _record_perf(self, task_state: TaskState) -> None:
        """Record per-request performance metrics into :attr:`perf_collector`.

        For multi-turn benchmarks each assistant message carries its own
        ``perf_metrics`` and is recorded as a separate request tagged with
        its 0-based ``turn_index``.  Falls back to ``task_state.output`` for
        solvers that set the output directly without appending to messages.
        """
        assistant_messages = [(t, m) for t, m in enumerate(task_state.messages) if m.role == 'assistant']
        self._perf_request_count += len(assistant_messages) or 1
        perfs = [
            (turn_index, message.perf_metrics)
            for turn_index, message in assistant_messages
            if message.perf_metrics is not None
        ]
        if not perfs and task_state.output.perf_metrics is not None:
            perfs = [(0, task_state.output.perf_metrics)]
        for turn_index, perf in perfs:
            self.perf_collector.record(perf, sample_index=task_state.sample_id, turn_index=turn_index)
        self._perf_metric_count += len(perfs)

    def _aggregate_scores(
        self,
        dataset_dict: Dict[str, Dataset],
        context: _PoolContext,
        results_by_subset: Dict[str, List[Tuple[TaskState, Optional[SampleScore]]]],
    ) -> Dict[str, List[AggScore]]:
        """
        Phase 3 – aggregate per-sample scores into subset-level metrics.

        For standard benchmarks the pool scores are combined with cached scores
        and passed directly to ``benchmark.aggregate_scores``.

        For batch-scoring benchmarks :meth:`BatchReviewer.review_subset` is invoked
        first to produce final per-sample scores from all collected task states.

        Args:
            dataset_dict: Subset iteration order.
            context: Pool context from :meth:`_collect_work_items`.
            results_by_subset: Per-subset pool results from :meth:`_run_pool`.

        Returns:
            Mapping of subset name → aggregated scores.  Empty subsets omitted.
        """
        agg_score_dict: Dict[str, List[AggScore]] = {}

        for subset in dataset_dict:
            cached_scores = context.cached_scores_by_subset.get(subset, [])
            pool_results = results_by_subset.get(subset, [])

            if self.benchmark.use_batch_scoring:
                pending = context.review_pending_by_subset.get(subset, [])
                new_task_states = [ts for ts, _ in pool_results]

                def on_batch_error(task_state: TaskState, exc: Exception) -> None:
                    if not self.task_config.ignore_errors:
                        raise exc
                    self._execution_tracker.record_error(subset)
                    logger.warning(f'Batch review failed for sample {task_state.sample_id}: {exc}')

                batch_scores = self.batch_reviewer.review_subset(
                    subset,
                    pending + new_task_states,
                    review_fn=self._review_task_state,
                    on_error=on_batch_error,
                )
                all_scores = cached_scores + batch_scores
            else:
                new_scores = [sc for _, sc in pool_results if sc is not None]
                all_scores = cached_scores + new_scores

            if not all_scores and not self.benchmark.aggregate_empty_scores:
                logger.info(f'No valid scores generated for subset: {subset}, skipping.')
                continue

            logger.info(f'Aggregating scores for subset: {subset}')
            self._sample_scores_by_subset[subset] = all_scores
            aggregated = self.benchmark.aggregate_subset(subset, sample_scores=all_scores)
            if aggregated:
                agg_score_dict[subset] = aggregated

        return agg_score_dict

    def _predict_sample(self, sample: Sample, model_prediction_dir: str) -> TaskState:
        """
        Run model inference on a single sample.

        Args:
            sample: The sample to predict.
            model_prediction_dir: Directory for storing model predictions.

        Returns:
            TaskState: The task state containing the prediction result.
        """
        logger.debug(f'\n{sample.pretty_print()}')
        directory = os.getenv('EVALSCOPE_TRACE_DIR')
        if not directory or self.benchmark.name == 'recorded_agent':
            return self.benchmark.run_inference(model=self.model, sample=sample, output_dir=model_prediction_dir)

        from uuid import uuid4

        from evalscope.trace.convert import capture, capture_failure

        attempt = f'{self.benchmark.name}:{sample.id}:{uuid4().hex}'
        run = os.path.basename(os.path.normpath(self.task_config.work_dir))
        harbor = getattr(self.benchmark, 'manages_trial', False)
        try:
            task_state = self.benchmark.run_inference(model=self.model, sample=sample, output_dir=model_prediction_dir)
        except Exception as exc:
            agent = self.task_config.agent_config
            if agent or harbor:
                framework = getattr(agent, 'framework', None) or getattr(self.benchmark, 'agent_name', 'native')
                engine = getattr(self.benchmark, 'environment_type', None) or getattr(agent, 'environment', None)
                if not engine and self.task_config.sandbox.enabled:
                    engine = self.task_config.sandbox.engine
                try:
                    capture_failure(
                        directory,
                        attempt,
                        framework,
                        engine,
                        type(exc).__name__,
                        run,
                        'execution',
                        partial=getattr(exc, 'trace_events', ()),
                    )
                except Exception as store_error:
                    logger.warning(f'Failed to store agent error ({type(store_error).__name__})')
            raise
        if task_state.agent_trace:
            try:
                capture(task_state, directory, self.benchmark.name, harbor=harbor, attempt=attempt, run=run)
            except Exception as exc:
                logger.warning(
                    f'Independent trace unavailable for {attempt} ({type(exc).__name__}); retaining prediction.'
                )
        return task_state

    def _review_task_state(self, task_state: TaskState) -> SampleScore:
        """
        Compute evaluation metrics for a single task state.

        Args:
            task_state: The task state to review.

        Returns:
            SampleScore: The evaluation score for the task state.
        """
        sample_score = self.benchmark.calculate_metrics(task_state=task_state)
        return sample_score

    def get_report(self, agg_score_dict: Dict[str, List[AggScore]], execution_summary: ExecutionSummary) -> Report:
        """
        Generate a comprehensive evaluation report from aggregated scores.

        This method handles:
        1. Creating the evaluation report from scores
        2. Generating and displaying a summary table
        3. Optionally generating detailed analysis
        4. Saving the report to file

        Args:
            agg_score_dict: Dictionary mapping subset names to their aggregated scores.

        Returns:
            Report: The complete evaluation report.
        """
        # Get paths for saving the report
        report_path = self.cache_manager.get_report_path()
        report_file = self.cache_manager.get_report_file()

        if agg_score_dict:
            report = self.benchmark.generate_report(
                scores=agg_score_dict, model_name=self.model_name, output_dir=report_path
            )
        else:
            report = Report(
                name=self.benchmark_name,
                dataset_name=self.benchmark_name,
                dataset_pretty_name=self.benchmark.pretty_name,
                dataset_description=self.benchmark.description,
                model_name=self.model_name,
            )
        report.judge_summary = summarize_judge_runs(self._sample_scores_by_subset.values())
        report.execution_summary = execution_summary

        # Generate and display a summary table of results
        if agg_score_dict:
            try:
                report_table = gen_table(report_list=[report], add_overall_metric=self.benchmark.add_overall_metric)
                logger.info(f'\n{self.benchmark_name} report table:\n{report_table} \n')
            except Exception as e:
                logger.error(f'Failed to generate report table: {e}')

        # Inject perf metrics into the report when collect_perf is enabled
        if self.task_config.collect_perf:
            perf_metrics = self.perf_collector.get_perf_dict()
            perf_metrics['coverage'] = {
                'requests_with_metrics': self._perf_metric_count,
                'total_requests': self._perf_request_count,
            }
            from evalscope.metrics.semantics import attach_perf_semantics

            report.perf_metrics = attach_perf_semantics(perf_metrics)

        # Save the complete report to file
        report.to_json(report_file)
        report_kind = 'report' if agg_score_dict else 'incomplete no-score report'
        logger.info(f'Dump {report_kind} to: {report_file} \n')

        # Print per-benchmark perf table when perf data is available
        if self.task_config.collect_perf and report.perf_metrics:
            try:
                perf_table = gen_perf_table(report_list=[report])
                if perf_table:
                    logger.info(f'\n{self.benchmark_name} perf table:\n{perf_table}\n')
            except Exception:
                logger.error('Failed to generate perf table.')

        return report

    def finalize(self, *args, **kwargs):
        self.benchmark.finalize(*args, **kwargs)
        self.cache_manager.close()
