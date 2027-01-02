"""Build filterable report listings from cached metadata without depending on Flask."""

import os
from datetime import datetime

from pydantic import BaseModel

from evalscope.metrics.semantics import PrimaryMetricRef
from evalscope.report import ReportRef, get_report_list
from evalscope.report.data_frames import report_model_dir, scan_report_refs
from evalscope.service.api_models import ListReportsGroupedResponse, ListReportsResponse
from evalscope.service.report_meta_cache import (
    Fingerprint,
    build_report_meta_cached,
    list_etag,
    prune_report_meta_cache,
    report_ref_fingerprint,
)
from evalscope.service.utils import read_task_manifest, recorded_start_time
from evalscope.utils.logger import get_logger
from evalscope.utils.uri_utils import sanitize_endpoint

logger = get_logger()

# Bump when list metadata derivation changes, so old clients revalidate after upgrades.
_LIST_METADATA_VERSION = 2


def _extract_timestamp(ref: ReportRef, root: str) -> str:
    """Return when the run started: its task manifest, its id, its directory name, or finally its mtime.

    The directory mtime changes when outputs are copied, restored or rewritten, so it is only a last resort.
    """
    run_dir = os.path.join(root, ref.run_id)
    recorded = recorded_start_time(ref.run_id, run_dir)
    if recorded:
        return recorded
    # Directory names typically look like "20260423_201338"
    for fmt in ('%Y%m%d_%H%M%S', '%Y%m%d'):
        try:
            return datetime.strptime(ref.run_id, fmt).isoformat()
        except ValueError:
            continue
    # Fall back to directory modification time
    if os.path.isdir(run_dir):
        return datetime.fromtimestamp(os.path.getmtime(run_dir)).isoformat()
    return ''


def _build_report_meta(ref: ReportRef, root: str) -> dict | None:
    """Load a report and return lightweight metadata for the list endpoint.

    Reads only the report JSON files, never the run's YAML config: the list needs
    none of the config, and requiring it dropped config-less report directories.
    The service-written task manifest is the single tolerated sidecar: it carries
    the run's display identity (alias / endpoint) and is optional.
    """
    try:
        report_list = get_report_list([report_model_dir(root, ref)])
    except Exception:
        logger.warning(f'Skipping report {ref.key}: failed to load', exc_info=True)
        return None

    if not report_list:
        return None

    dataset_names = [r.dataset_name for r in report_list]
    primary_metrics = [
        PrimaryMetricRef(
            dataset_name=r.dataset_name,
            dataset_pretty_name=r.dataset_pretty_name or r.dataset_name,
            identity=metric.identity,
            score=metric.score,
            semantics=metric.semantics,
        ).model_dump(mode='json')
        for r in report_list
        if (metric := r.primary_metric)
    ]
    item = {
        'run_id': ref.run_id,
        'model_id': ref.model_id,
        'model_name': report_list[0].model_name,
        'dataset_name': ', '.join(dataset_names),
        'dataset_pretty_name': ', '.join(r.dataset_pretty_name or r.dataset_name for r in report_list),
        'num_samples': sum(
            r.execution_summary.requested if r.execution_summary is not None else r.num or 0 for r in report_list
        ),
        'timestamp': _extract_timestamp(ref, root),
        'primary_metrics': primary_metrics,
        # Keep individual dataset names for per-dataset filtering.
        '_datasets': dataset_names,
    }
    _enrich_with_task_identity(item, root, ref)
    return item


def _enrich_with_task_identity(item: dict, root: str, ref: ReportRef) -> None:
    """Attach the run's alias and sanitized endpoint from its task manifest, when present.

    The manifest is written by the service at task launch; CLI runs and older
    outputs have none, in which case the item keeps no identity fields.
    """
    manifest = read_task_manifest(os.path.join(root, ref.run_id))
    if not manifest:
        return
    alias = manifest.get('alias')
    if isinstance(alias, str) and alias.strip():
        item['alias'] = alias.strip()
    endpoint = sanitize_endpoint(manifest.get('endpoint') or manifest.get('api_url'))
    if endpoint:
        item['api_host'] = endpoint


def _group_items_by_model(items: list[dict]) -> list[dict]:
    """Group for display only, keeping every run and its own primary metrics."""
    buckets: dict[str, list[dict]] = {}
    for item in items:
        buckets.setdefault(item['model_name'], []).append(item)

    groups = []
    for model_name, children in buckets.items():
        children.sort(key=lambda child: child['timestamp'], reverse=True)
        dataset_names = sorted({ds for child in children for ds in child['_datasets']})
        stripped_children = [{k: v for k, v in child.items() if k != '_datasets'} for child in children]

        groups.append(
            {
                'model_name': model_name,
                'dataset_name': ', '.join(dataset_names),
                'timestamp': children[0]['timestamp'],
                'report_count': len(children),
                'dataset_count': len(dataset_names),
                'num_samples': sum(child['num_samples'] for child in children),
                'refs': [f'{child["run_id"]}/{child["model_id"]}' for child in children],
                'children': stripped_children,
            }
        )
    return groups


SORT_KEYS = {
    'model': lambda x: x['model_name'].lower(),
    'dataset': lambda x: x['dataset_name'].lower(),
    'time': lambda x: x['timestamp'],
}


def _load_report_metas(root: str) -> tuple[list[dict], list[tuple[str, Fingerprint]]]:
    """Load list metadata for every report under ``root``, memoized by fingerprint."""
    fingerprints: list[tuple[str, Fingerprint]] = []
    items: list[dict] = []
    for ref in scan_report_refs(root):
        fingerprint = report_ref_fingerprint(root, ref)
        fingerprints.append((ref.key, fingerprint))
        meta = build_report_meta_cached(root, ref, fingerprint, _build_report_meta)
        if meta is not None:
            items.append(meta)
    prune_report_meta_cache(root, (ref_key for ref_key, _ in fingerprints))
    return items, fingerprints


def _apply_report_filters(items: list[dict], search: str, models_filter: str, datasets_filter: str) -> list[dict]:
    """Narrow the metadata list by fuzzy search, model set and dataset set."""
    if search:
        items = [
            it
            for it in items
            if search in it['model_name'].lower()
            or search in it['dataset_name'].lower()
            or search in it['dataset_pretty_name'].lower()
            or search in str(it.get('alias') or '').lower()
            or search in str(it.get('api_host') or '').lower()
            or search in it['run_id'].lower()
        ]
    if models_filter:
        model_set = {m.strip().lower() for m in models_filter.split(';') if m.strip()}
        items = [it for it in items if it['model_name'].lower() in model_set]
    if datasets_filter:
        ds_set = {d.strip().lower() for d in datasets_filter.split(';') if d.strip()}
        items = [it for it in items if any(d.lower() in ds_set for d in it['_datasets'])]
    return items


class ReportListQuery(BaseModel):
    """Normalized list parameters in the stable order used by the HTTP cache key."""

    search: str
    models: str
    datasets: str
    sort_by: str
    sort_order: str
    group_by: str
    page: int
    page_size: int


def list_report_page(root: str, query: ReportListQuery) -> tuple[ListReportsResponse | ListReportsGroupedResponse, str]:
    """Return one page and its ETag, keeping filter options independent of the current page."""
    items, fingerprints = _load_report_metas(root)
    filters = {
        'available_models': sorted({it['model_name'] for it in items}),
        'available_datasets': sorted({ds for it in items for ds in it['_datasets']}),
    }
    items = _apply_report_filters(items, query.search, query.models, query.datasets)
    grouped = query.group_by == 'model'
    if grouped:
        items = _group_items_by_model(items)
    items.sort(key=SORT_KEYS[query.sort_by], reverse=query.sort_order == 'desc')
    start = (query.page - 1) * query.page_size
    page_items = items[start : start + query.page_size]
    if not grouped:
        # Cached records are shared between requests. Never remove fields in place.
        page_items = [{k: v for k, v in item.items() if k != '_datasets'} for item in page_items]
    response = ListReportsGroupedResponse if grouped else ListReportsResponse
    page = response(reports=page_items, total=len(items), page=query.page, page_size=query.page_size, filters=filters)
    parts = [f'meta_version={_LIST_METADATA_VERSION}', *[f'{key}={value}' for key, value in query.model_dump().items()]]
    return page, list_etag(fingerprints, parts)
