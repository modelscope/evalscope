# Copyright (c) Alibaba, Inc. and its affiliates.
"""
Run evaluation for LLMs.
"""

import os
from argparse import Namespace
from typing import Dict, List, Union

from evalscope.config import TaskConfig, load_task_config_snapshot, parse_task_config
from evalscope.constants import DEFAULT_WORK_DIR, EvalBackend
from evalscope.evaluation_versioning import (
    ResolvedBenchmarkSpec,
    build_evaluation_identity,
    build_generated_evaluation_metadata,
    validate_cached_evaluation_identity,
    validate_prediction_agent,
)
from evalscope.plugins import load_plugins, loaded_plugins
from evalscope.utils.io_utils import OutputsStructure, current_time
from evalscope.utils.logger import configure_logging, get_logger
from evalscope.utils.model_utils import seed_everything
from evalscope.utils.resource_utils import compute_eval_total_count

logger = get_logger()


def run_task(task_cfg: Union[str, dict, TaskConfig, List[TaskConfig], Namespace]) -> Union[dict, List[dict]]:
    """Run evaluation task(s) based on the provided configuration."""
    # If task_cfg is a list, run each task individually
    if isinstance(task_cfg, list):
        return [run_task(cfg) for cfg in task_cfg]

    task_cfg = parse_task_config(task_cfg)
    if task_cfg.dry_run:
        logger.info('[dry-run] Parsed TaskConfig — skipping inference.')
        logger.info(task_cfg)
        return {}
    from evalscope.agent.harbor.config import worker_environment

    overrides = worker_environment(task_cfg)
    if overrides and any(os.getenv(key) != value for key, value in overrides.items()):
        import multiprocessing
        from concurrent.futures import ProcessPoolExecutor

        with ProcessPoolExecutor(max_workers=1, mp_context=multiprocessing.get_context('spawn')) as executor:
            return executor.submit(_run_harbor_worker, task_cfg).result()
    return run_single_task(task_cfg)


def _run_harbor_worker(task_cfg: TaskConfig) -> dict:
    from evalscope.agent.harbor.config import worker_environment

    os.environ.update(worker_environment(task_cfg))
    return run_single_task(task_cfg)


def run_single_task(task_cfg: TaskConfig) -> dict:
    """Run a single evaluation task."""
    if task_cfg.seed is not None:
        seed_everything(task_cfg.seed)
    outputs = setup_work_directory(task_cfg)
    configure_logging(task_cfg.debug, os.path.join(outputs.logs_dir, 'eval_log.log'))
    for plugin in loaded_plugins():
        logger.info(f'Using {plugin.describe()}')

    if task_cfg.eval_backend != EvalBackend.NATIVE:
        result = run_non_native_backend(task_cfg, outputs)
    else:
        logger.info('Running with native backend')
        try:
            result = evaluate_model(task_cfg, outputs)

            logger.info(f'Finished evaluation for {task_cfg.model_id} on {task_cfg.datasets}')
            logger.info(f'Output directory: {outputs.outputs_dir}')
        finally:
            shutdown_sandbox_service_if_enabled(task_cfg)

    return result


def shutdown_sandbox_service_if_enabled(task_cfg: TaskConfig) -> None:
    """Tear down sandbox managers before Python starts interpreter shutdown."""
    if not task_cfg.sandbox or not task_cfg.sandbox.enabled:
        return

    try:
        from evalscope.api.sandbox import shutdown_sandbox_service

        shutdown_sandbox_service()
    except Exception as exc:
        logger.warning(f'Failed to shut down sandbox service: {exc}')


def setup_work_directory(task_cfg: TaskConfig):
    """Set the working directory for the task."""
    # Get current time
    run_time = current_time().strftime('%Y%m%d_%H%M%S')
    # use cache
    if task_cfg.use_cache:
        task_cfg.work_dir = task_cfg.use_cache
        logger.info(f'Set resume from {task_cfg.work_dir}')
    elif not task_cfg.no_timestamp:
        task_cfg.work_dir = os.path.join(task_cfg.work_dir, run_time)
    # Expand '~' once here: benchmarks and backends build paths from task_cfg.work_dir directly, so it
    # must name the same directory as the outputs and cache, not a literal '~' under the current directory.
    task_cfg.work_dir = os.path.expanduser(task_cfg.work_dir)

    outputs = OutputsStructure(outputs_dir=task_cfg.work_dir)

    # Unify the output directory structure
    if task_cfg.eval_backend == EvalBackend.OPEN_COMPASS:
        task_cfg.eval_config['time_str'] = run_time
    elif task_cfg.eval_backend == EvalBackend.VLM_EVAL_KIT:
        task_cfg.eval_config['work_dir'] = task_cfg.work_dir
    elif task_cfg.eval_backend == EvalBackend.RAG_EVAL:
        from evalscope.backend.rag_eval import Tools

        eval_cfg = task_cfg.eval_config
        tool = getattr(eval_cfg, 'tool', '').lower()
        if tool == Tools.MTEB:
            eval_cfg.eval.output_folder = task_cfg.work_dir
        elif tool == Tools.CLIP_BENCHMARK:
            eval_cfg.eval.output_dir = task_cfg.work_dir
    return outputs


def run_non_native_backend(task_cfg: TaskConfig, outputs: OutputsStructure) -> dict:
    """Run evaluation using a non-native backend."""
    eval_backend = task_cfg.eval_backend
    eval_config = task_cfg.eval_config

    if eval_config is None:
        logger.warning(f'Got eval_backend {eval_backend}, but eval_config is not provided.')

    backend_manager_class = get_backend_manager_class(eval_backend)
    backend_manager = backend_manager_class(config=eval_config)

    task_cfg.dump_yaml(outputs.configs_dir)
    logger.info(task_cfg)

    backend_manager.run()

    return dict()


def get_backend_manager_class(eval_backend: EvalBackend):
    """Get the backend manager class based on the evaluation backend."""
    if eval_backend == EvalBackend.OPEN_COMPASS:
        logger.info('Using OpenCompassBackendManager')
        from evalscope.backend.opencompass import OpenCompassBackendManager

        return OpenCompassBackendManager
    elif eval_backend == EvalBackend.VLM_EVAL_KIT:
        logger.info('Using VLMEvalKitBackendManager')
        from evalscope.backend.vlm_eval_kit import VLMEvalKitBackendManager

        return VLMEvalKitBackendManager
    elif eval_backend == EvalBackend.RAG_EVAL:
        logger.info('Using RAGEvalBackendManager')
        from evalscope.backend.rag_eval import RAGEvalBackendManager

        return RAGEvalBackendManager
    elif eval_backend == EvalBackend.THIRD_PARTY:
        raise NotImplementedError(f'Not implemented for evaluation backend {eval_backend}')


def evaluate_model(task_config: TaskConfig, outputs: OutputsStructure) -> dict:
    """Evaluate the model based on the provided task configuration."""
    from evalscope.api.evaluator import Evaluator
    from evalscope.api.model.lazy_model import LazyModel
    from evalscope.api.registry import create_evaluator, get_benchmark
    from evalscope.evaluator import DefaultEvaluator
    from evalscope.report import Report, gen_html_report_file, gen_perf_table, gen_table
    from evalscope.utils.tqdm_utils import TqdmLogging as tqdm
    from evalscope.utils.tqdm_utils import make_tracker

    if getattr(task_config.agent_config, 'mode', None) == 'external':
        from evalscope.api.registry import BENCHMARK_REGISTRY

        for name in task_config.datasets:
            meta = BENCHMARK_REGISTRY.get(name)
            if meta is not None:
                route = task_config.execution_route(name)
                if route.cli_controls_generation and task_config.generation_config.model_fields_set - {'batch_size'}:
                    logger.warning(
                        f'{name}: {route.framework} controls model requests. generation_config does not apply to this CLI.'
                    )

    # Initialize evaluator
    eval_results = {}
    # Initialize model with lazy loading (model will only be loaded when actually needed)
    model = LazyModel(task_config=task_config)
    # Initialize evaluators for each dataset
    evaluators: List[Evaluator] = []
    resolved_benchmarks: Dict[str, ResolvedBenchmarkSpec] = {}
    evaluation_versions: Dict[str, str] = {}
    for dataset_name in task_config.datasets:
        # Create evaluator for each dataset
        benchmark = get_benchmark(dataset_name, task_config)
        # Validate only on the execution path. ``get_benchmark`` is also a metadata helper and
        # must not reject a configuration before an evaluation has been requested.
        benchmark.validate_judge_strategy()
        evaluator = create_evaluator(
            benchmark=benchmark,
            model=model,
            outputs=outputs,
            task_config=task_config,
        )
        evaluators.append(evaluator)

        meta = benchmark.benchmark_meta
        resolved_benchmarks[dataset_name] = ResolvedBenchmarkSpec.from_adapter(benchmark, task_config)
        evaluation_versions[dataset_name] = meta.evaluation_version

    evaluation_identity = build_evaluation_identity(resolved_benchmarks, evaluation_versions, task_config)
    previous_snapshot = None
    if task_config.use_cache:
        snapshot_path = os.path.join(outputs.outputs_dir, OutputsStructure.CONFIGS_DIR, 'task_config.yaml')
        previous_snapshot = load_task_config_snapshot(snapshot_path)
        old_limit, limit = (previous_snapshot or {}).get('limit'), task_config.limit
        expanding = (
            isinstance(old_limit, int)
            and old_limit > 0
            and (limit is None or (isinstance(limit, int) and limit > old_limit))
            and not (task_config.rerun_review or task_config.agent_config)
            and all(isinstance(ev, DefaultEvaluator) and not ev.benchmark.use_batch_scoring for ev in evaluators)
        )
        # Check all other settings at the old limit, retaining the new identity for the report.
        expected = evaluation_identity
        if expanding:
            prior = task_config.model_copy(update={'limit': old_limit})
            expected = build_evaluation_identity(resolved_benchmarks, evaluation_versions, prior)
        cache_sources = validate_cached_evaluation_identity(previous_snapshot, expected, task_config.rerun_review)
        if expanding:
            if cache_sources:
                raise ValueError('Cannot expand a cache with overridden predictions. Start a fresh run.')
            for evaluator in evaluators:
                evaluator.prepare_cache_expansion()
        if previous_snapshot and task_config.rerun_review:
            for spec in resolved_benchmarks.values():
                validate_prediction_agent(previous_snapshot, spec, task_config)
        for benchmark_name, source in cache_sources.items():
            evaluation_identity.benchmarks[benchmark_name].cache_source = source
            if task_config.rerun_review:
                logger.warning(
                    f'Forcing prediction reuse for {benchmark_name} with rerun_review=True; '
                    f'previous identity is {source.fingerprint}.'
                )
        if task_config.rerun_review:
            for identity in evaluation_identity.benchmarks.values():
                identity.review_pending = True
        if previous_snapshot and previous_snapshot.get('model_id') != task_config.model_id:
            previous_snapshot = None

    # Persist pending state before any review file can be replaced, including on forced same-identity reruns.
    task_config.dump_yaml(
        outputs.configs_dir,
        build_generated_evaluation_metadata(resolved_benchmarks, evaluation_identity, previous_snapshot),
        strict=True,
    )
    logger.info(task_config)

    tracker_ctx = make_tracker(
        task_config.enable_progress_tracker,
        work_dir=outputs.outputs_dir,
        pipeline='eval',
        total_count=compute_eval_total_count(task_config),
    )
    # Run evaluation for each evaluator (outermost progress stage)
    with tracker_ctx:
        with tqdm(
            evaluators,
            desc='Running[eval]',
            total=len(evaluators),
            unit='benchmark',
            logger=logger,
        ) as pbar:
            for i, evaluator in enumerate(pbar):
                res_dict = evaluator.eval()
                identity = evaluation_identity.benchmarks[evaluator.benchmark_name]
                if identity.review_pending and isinstance(res_dict, Report):
                    identity.review_pending = False
                    task_config.dump_yaml(
                        outputs.configs_dir,
                        build_generated_evaluation_metadata(
                            resolved_benchmarks, evaluation_identity, previous_snapshot
                        ),
                        strict=True,
                    )
                eval_results[evaluator.benchmark_name] = res_dict
                analysis_config = task_config.resolved_analysis_config()
                if analysis_config is not None and isinstance(res_dict, Report):
                    try:
                        from evalscope.analysis.diagnosis import diagnose_benchmark, render_markdown
                        from evalscope.report.diagnosis import load_diagnosis

                        diagnosis = diagnose_benchmark(
                            outputs.outputs_dir, task_config.model_id, evaluator.benchmark_name, analysis_config
                        )
                        _, active = load_diagnosis(outputs.outputs_dir, task_config.model_id, evaluator.benchmark_name)
                        res_dict.analysis = render_markdown(active or diagnosis, analysis_config.language)
                    except Exception as exc:
                        logger.warning(
                            f'Analysis unavailable for {evaluator.benchmark_name}: {type(exc).__name__}: {exc}'
                        )
                # Release evaluator immediately after eval to avoid
                # accumulating all benchmark objects in memory simultaneously
                evaluators[i] = None

    # Make overall report
    try:
        report_table: str = gen_table(reports_path_list=[outputs.reports_dir], add_overall_metric=True)
        logger.info(f'Overall report table: \n{report_table} \n')
    except Exception as e:
        logger.error(f'Failed to generate report table: {e}')

    # Make overall perf table
    try:
        perf_table = gen_perf_table(reports_path_list=[outputs.reports_dir])
        if perf_table:
            logger.info(f'Overall perf table: \n{perf_table} \n')
    except Exception:
        logger.error('Failed to generate perf table.')

    # Generate interactive HTML report
    try:
        html_path = gen_html_report_file(outputs.reports_dir)
        logger.info(f'HTML report generated: {html_path}')
    except Exception as e:
        logger.error(f'Failed to generate HTML report: {e}')
    # Clean up
    if model is not None:
        import gc

        del model
        del evaluators
        gc.collect()

        from evalscope.utils.import_utils import check_import

        if check_import('torch', raise_warning=False):
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    return eval_results


def main():
    from evalscope.arguments import check_eval_type, parse_args

    args = parse_args()
    # Plugins load once, when the process starts; ``--plugin`` is not a TaskConfig field.
    load_plugins(vars(args).pop('plugins', None))
    check_eval_type(args.eval_type)
    run_task(args)


if __name__ == '__main__':
    main()
