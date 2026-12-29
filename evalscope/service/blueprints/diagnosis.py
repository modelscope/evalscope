"""Diagnosis and same-question comparison routes for saved reports."""

import os
from pathlib import Path

from flask import jsonify, request
from flask.typing import ResponseReturnValue
from pydantic import ValidationError
from yaml import YAMLError

from evalscope.analysis.compare import ComparisonDetails, compare_outcomes
from evalscope.api.analysis import AnalysisModelConfig, AnalysisReportConfig, SampleKey
from evalscope.report import ReportRef
from evalscope.report.data_frames import report_model_dir
from evalscope.report.diagnosis import diagnosis_dir, iter_diagnostic_samples, load_diagnosis, load_diagnosis_snapshot
from evalscope.service.api_models import (
    ComparisonRequest,
    ComparisonResponse,
    DiagnosisResponse,
    DiagnosisRunRequest,
    SampleDiagnosesResponse,
)
from evalscope.service.responses import json_response
from evalscope.service.utils import active_task_ids, run_in_subprocess
from evalscope.utils.logger import get_logger
from evalscope.utils.uri_utils import validate_http_endpoint

from .reports import _parse_path_ref, _refresh_html_report, _root_path, bp_reports

logger = get_logger()


def _dataset_name() -> str:
    dataset = request.args.get('dataset_name', '')
    if not dataset or '/' in dataset or '\\' in dataset or '\x00' in dataset or dataset in ('.', '..'):
        raise ValueError('Invalid dataset_name')
    return dataset


def _checked_run(root: Path, ref: ReportRef, dataset: str, *, writing: bool = False) -> Path:
    run = (root / ref.run_id).resolve()
    source = Path(report_model_dir(str(root), ref), f'{dataset}.json').resolve()
    if dataset in ('.', '..') or not run.is_relative_to(root) or not source.is_relative_to(run):
        raise ValueError('Invalid report path')
    if writing:
        base = diagnosis_dir(str(run), ref.model_id, dataset)
        if any(not path.resolve().is_relative_to(run) for path in (base, base / 'cache', base / 'diagnose')):
            raise ValueError('Invalid report path')
    if not source.is_file():
        raise FileNotFoundError('Dataset report not found')
    return run


@bp_reports.route('/runs/<run_id>/models/<model_id>/diagnosis', methods=['GET'])
def get_diagnosis(run_id: str, model_id: str) -> ResponseReturnValue:
    """Read diagnostic facts without starting analysis or a paid request."""
    try:
        ref = _parse_path_ref(run_id, model_id)
        dataset = _dataset_name()
        root = os.path.join(_root_path(), ref.run_id)
        status, report = load_diagnosis(root, ref.model_id, dataset)
        return json_response(DiagnosisResponse, {'status': status, 'report': report})
    except ValueError:
        return jsonify({'error': 'Invalid report reference or dataset_name'}), 400
    except OSError:
        return jsonify({'error': 'Diagnostic samples unavailable; rerun evalscope analyze.'}), 409


def _compare_reports(
    baseline: ReportRef, candidate: ReportRef, dataset: str, subset_weights: dict[str, float] | None = None
) -> ComparisonDetails:
    root = Path(_root_path()).resolve()
    active = active_task_ids()
    for ref in (baseline, candidate):
        if ref.run_id in active:
            raise ValueError('Wait for both evaluations to finish')
        try:
            _checked_run(root, ref, dataset)
        except FileNotFoundError as error:
            raise ValueError(str(error)) from error
    return compare_outcomes(
        root / baseline.run_id,
        root / candidate.run_id,
        benchmark=dataset,
        baseline_model=baseline.model_id,
        candidate_model=candidate.model_id,
        subset_weights=subset_weights,
    )


@bp_reports.route('/compare', methods=['POST'])
def compare_reports() -> ResponseReturnValue:
    """Compare existing reviews without inference or automatically starting diagnosis."""
    try:
        options = ComparisonRequest.model_validate(request.get_json(silent=True))
        candidate = ReportRef.parse(options.candidate)
        details = _compare_reports(
            ReportRef.parse(options.baseline), candidate, options.dataset, options.subset_weights
        )
    except ValidationError:
        return jsonify({'error': 'Invalid comparison request or report data'}), 400
    except ValueError as error:
        return jsonify({'error': str(error)}), 409
    except (OSError, YAMLError):
        return jsonify({'error': 'Saved reviews or evaluation settings unavailable'}), 409

    issues: dict[str, list[int]] = {}
    try:
        status, _, target = load_diagnosis_snapshot(
            os.path.join(_root_path(), candidate.run_id), candidate.model_id, options.dataset
        )
        if status == 'ready' and details.comparison.regressed:
            issues = details.comparison.regression_samples(iter_diagnostic_samples(target))
    except (ValueError, OSError):
        status = 'error'
    return json_response(
        ComparisonResponse,
        {
            'details': details,
            'diagnosis_status': status,
            'regression_samples': issues,
        },
    )


def _analyze_saved_report(run_dir: str, model: str, dataset: str, config: AnalysisReportConfig) -> str | None:
    from evalscope.analysis.diagnosis import MissingFactsSettingsError, diagnose_benchmark

    try:
        diagnose_benchmark(run_dir, model, dataset, config, inherit_facts=True)
    except MissingFactsSettingsError as error:
        return str(error)
    return None


@bp_reports.route('/runs/<run_id>/models/<model_id>/diagnosis', methods=['POST'])
def run_diagnosis(run_id: str, model_id: str) -> ResponseReturnValue:
    """Analyze one completed dataset without rerunning evaluation."""

    if request.headers.get('Sec-Fetch-Site') in ('same-site', 'cross-site'):
        return jsonify({'error': 'Open the report in EvalScope to start analysis'}), 403

    try:
        ref = _parse_path_ref(run_id, model_id)
        dataset = _dataset_name()
        options = DiagnosisRunRequest.model_validate(request.get_json(silent=True))
        model = None
        if options.level == 'diagnose':
            if not options.model_id or not options.model_id.strip():
                raise ValueError('Enter an explicit analysis model')
            validate_http_endpoint(options.api_url)
            key = options.api_key.get_secret_value().strip() if options.api_key else ''
            if key.startswith('env:'):
                raise ValueError('Enter a literal API key in the Web form')
            # An empty form field must not forward the server's evaluation key to a user-selected endpoint.
            model = AnalysisModelConfig(
                model_id=options.model_id.strip(), api_url=options.api_url.strip(), api_key=key or 'EMPTY'
            )
        elif any(value is not None for value in (options.model_id, options.api_url, options.api_key)):
            raise ValueError('Basic analysis does not take a model configuration')
    except ValidationError:
        return jsonify({'error': 'Invalid analysis configuration'}), 400
    except ValueError as error:
        return jsonify({'error': str(error)}), 400

    if ref.run_id in active_task_ids():
        return jsonify({'error': 'Wait for the evaluation to finish before analyzing its results'}), 409
    root = Path(_root_path()).resolve()
    try:
        run_dir = _checked_run(root, ref, dataset, writing=True)
    except FileNotFoundError as error:
        return jsonify({'error': str(error)}), 404
    except ValueError as error:
        return jsonify({'error': str(error)}), 400

    samples = None
    if options.regression_baseline is not None:
        if options.level != 'diagnose' or options.scope != 'failed':
            return jsonify({'error': 'Regression scope requires model analysis of failed samples'}), 400
        try:
            details = _compare_reports(ReportRef.parse(options.regression_baseline), ref, dataset)
        except (OSError, ValueError, YAMLError):
            return jsonify({'error': 'Cannot verify regressions. Refresh the comparison.'}), 409
        samples = [SampleKey(subset=m.subset, index=m.candidate_index) for m in details.comparison.regressed]
        if not samples:
            return jsonify({'error': 'No regressions to diagnose'}), 409

    try:
        config = AnalysisReportConfig(
            level=options.level,
            model=model,
            max_diagnosed_samples=options.max_diagnosed_samples,
            scope=options.scope,
            samples=samples,
            include_trace=options.include_trace,
        )
        settings_error = run_in_subprocess(_analyze_saved_report, str(run_dir), ref.model_id, dataset, config)
        if settings_error is not None:
            return jsonify({'error': settings_error}), 409
        _refresh_html_report(str(run_dir / 'reports'))
        status, report = load_diagnosis(str(run_dir), ref.model_id, dataset)
        return json_response(DiagnosisResponse, {'status': status, 'report': report})
    except Exception as error:
        logger.warning(f'Could not analyze report {ref.key}: {type(error).__name__}')
        return jsonify({'error': 'Analysis could not finish. Check the report and model connection, then retry.'}), 500


@bp_reports.route('/runs/<run_id>/models/<model_id>/diagnosis/samples', methods=['GET'])
def get_sample_diagnoses(run_id: str, model_id: str) -> ResponseReturnValue:
    """Filter before paging; stale sample identities are never joined to current predictions."""
    try:
        ref = _parse_path_ref(run_id, model_id)
        dataset = _dataset_name()
        outcome = request.args.get('outcome')
        if outcome and outcome not in ('failed', 'unscored', 'risk'):
            raise ValueError('Invalid outcome')
        page, size = int(request.args.get('page', 1)), int(request.args.get('page_size', 50))
        if page < 1 or not 1 <= size <= 200:
            raise ValueError('Invalid page')
        root = os.path.join(_root_path(), ref.run_id)
        status, _, target = load_diagnosis_snapshot(root, ref.model_id, dataset)
        items, total = [], 0
        if status == 'ready':
            index = request.args.get('index')
            samples = iter_diagnostic_samples(
                target,
                subset=request.args.get('subset_name'),
                index=int(index) if index is not None else None,
                attribution=request.args.get('attribution'),
                issue=request.args.get('failure_type'),
                category=request.args.get('finding_category'),
                outcome=outcome,
            )
            for sample in samples:
                if (page - 1) * size <= total < page * size:
                    items.append(sample.model_dump(mode='json'))
                total += 1
        return json_response(
            SampleDiagnosesResponse, {'status': status, 'items': items, 'total': total, 'page': page, 'page_size': size}
        )
    except ValueError:
        return jsonify({'error': 'Invalid diagnosis query or stored sample data'}), 400
    except OSError:
        return jsonify({'error': 'Diagnostic samples unavailable; rerun evalscope analyze.'}), 409
