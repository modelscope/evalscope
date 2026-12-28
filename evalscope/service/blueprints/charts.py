"""Serve single-report and comparison charts with dashboard-specific presentation."""

import os
from typing import List, Optional, Tuple

import plotly.graph_objects as go
from flask import jsonify, request
from flask.typing import ResponseReturnValue
from pydantic import ValidationError

from evalscope.constants import PLOTLY_CDN_URL, PLOTLY_THEME
from evalscope.report import ReportRef, get_data_frame
from evalscope.report.data_frames import (
    get_comparison_quality_report_df,
    get_model_prediction,
    get_quality_metric_df,
    get_quality_report_df,
    get_single_dataset_df,
    load_multi_report_groups,
    load_report_bundle,
)
from evalscope.report.visualization import (
    plot_multi_report_bars,
    plot_multi_report_radar,
    plot_score_histogram,
    plot_single_dataset_scores,
    plot_single_report_scores,
    plot_single_report_sunburst,
)
from evalscope.utils.logger import get_logger

from .reports import _parse_path_ref, _root_path, bp_reports

logger = get_logger()


def _match_radar_slots(fig: go.Figure, refs: List[ReportRef], theme: str) -> None:
    """Keep the first three comparison colours tied to selection order, even when a model has no plotted score."""
    colors = ('#6c57e8', '#0a8a6e', '#d97706') if theme == 'light' else ('#818cf8', '#34d399', '#fbbf24')
    for rank, (ref, color) in enumerate(zip(refs, colors)):
        for trace in fig.data:
            if trace.name in (ref.model_id, f'{ref.model_id} ({ref.run_id})'):
                trace.update(legendrank=rank, line_color=color, marker_color=color)


def _apply_chart_theme(fig: go.Figure, theme: str) -> None:
    """Apply the Web console theme to a generated Plotly figure."""
    template = 'plotly_white' if theme == 'light' else PLOTLY_THEME
    fig.update_layout(template=template, paper_bgcolor='rgba(0,0,0,0)', font_family='system-ui, sans-serif')
    if any(trace.type == 'scatterpolar' for trace in fig.data):
        # A side legend takes the space needed by the angular labels in narrow frames.
        fig.update_layout(
            polar_bgcolor='rgba(0,0,0,0)',
            polar_radialaxis_angle=45,
            legend=dict(orientation='h', x=0.5, xanchor='center', y=-0.13, yanchor='top'),
            margin=dict(l=88, r=88, t=24, b=54),
        )


def _query_refs() -> List[ReportRef]:
    """Parse the repeated ``report={run_id}/{model_id}`` query parameter.

    Raises:
        ValueError: when a value is not a valid flat reference.
    """
    return [ReportRef.parse(value.strip()) for value in request.args.getlist('report') if value.strip()]


def _render_chart_html(fig: Optional[go.Figure]) -> Tuple[str, int, dict]:
    """Turn a figure into standalone Plotly HTML, or an empty-state page when there is nothing to plot."""
    if fig is None:
        return (
            '<html><body style="margin:0;color:#78849a;display:flex;align-items:center;'
            'justify-content:center;height:100vh;font-family:sans-serif;">No data to plot</body></html>',
            200,
            {'Content-Type': 'text/html'},
        )

    _apply_chart_theme(fig, request.args.get('theme', 'dark'))
    html = fig.to_html(full_html=True, include_plotlyjs=False, config={'responsive': True, 'displaylogo': False})
    plotly_script = f'<script src="{PLOTLY_CDN_URL}" charset="utf-8"></script>'
    html = html.replace('</head>', f'<style>body{{margin:0}}</style>{plotly_script}\n</head>')
    return html, 200, {'Content-Type': 'text/html'}


@bp_reports.route('/charts/<chart_type>', methods=['GET'])
def get_compare_chart(chart_type: str) -> ResponseReturnValue:
    """Generate a multi-report comparison chart as standalone HTML.

    Query params:
        root_path (str): output root directory
        report    (str): repeated ``{run_id}/{model_id}`` reference (one per compared report)
        theme     (str): 'light' | 'dark'; defaults to the existing dark report theme
    """
    if chart_type not in ('radar', 'grouped_bar'):
        return jsonify({'error': f'Unknown comparison chart type: {chart_type}'}), 400

    try:
        refs = _query_refs()
    except ValueError as e:
        return jsonify({'error': f'Invalid report reference: {e}'}), 400
    if not refs:
        return jsonify({'error': 'at least one report is required'}), 400

    try:
        quality_df = get_comparison_quality_report_df(load_multi_report_groups(_root_path(), refs))
        if chart_type == 'radar':
            fig = plot_multi_report_radar(quality_df)
            if fig is not None:
                _match_radar_slots(fig, refs, request.args.get('theme', 'dark'))
        else:
            fig = plot_multi_report_bars(quality_df)
        return _render_chart_html(fig)
    except Exception:
        logger.error('Failed to generate comparison chart', exc_info=True)
        return jsonify({'error': 'Failed to generate comparison chart'}), 500


@bp_reports.route('/runs/<run_id>/models/<model_id>/charts/<chart_type>', methods=['GET'])
def get_chart(run_id: str, model_id: str, chart_type: str) -> ResponseReturnValue:
    """Generate a single-report chart as standalone HTML.

    Path params:
        chart_type (str): 'scores' | 'sunburst' | 'dataset_scores' | 'histogram'

    Query params:
        root_path    (str): output root directory
        dataset_name (str): required for the 'dataset_scores' and 'histogram' charts
        subset_name  (str): required for the 'histogram' chart
        theme        (str): 'light' | 'dark'; defaults to the existing dark report theme
    """
    try:
        ref = _parse_path_ref(run_id, model_id)
    except ValidationError as e:
        return jsonify({'error': f'Invalid report reference: {e}'}), 400

    root = _root_path()
    try:
        if chart_type == 'histogram':
            # Score distribution histogram from prediction NScore values
            dataset_name = request.args.get('dataset_name', '')
            subset_name = request.args.get('subset_name', '')
            if not dataset_name or not subset_name:
                return jsonify({'error': 'dataset_name and subset_name are required for histogram'}), 400
            work_dir = os.path.join(root, ref.run_id)
            try:
                pred_df = get_model_prediction(work_dir, ref.model_id, dataset_name, subset_name)
            except FileNotFoundError:
                return _render_chart_html(None)
            fig = plot_score_histogram(pred_df)
        else:
            report_list, _, _ = load_report_bundle(root, ref)
            if chart_type == 'sunburst':
                fig = plot_single_report_sunburst(report_list)
            elif chart_type == 'dataset_scores':
                dataset_name = request.args.get('dataset_name', '')
                if not dataset_name:
                    return jsonify({'error': 'dataset_name is required for dataset_scores'}), 400
                report_df = get_data_frame(report_list=report_list, flatten_metrics=True, flatten_categories=True)
                ds_df = get_single_dataset_df(report_df, dataset_name)
                fig = plot_single_dataset_scores(get_quality_metric_df(report_list, ds_df))
            elif chart_type == 'scores':
                fig = plot_single_report_scores(get_quality_report_df(report_list))
            else:
                return jsonify({'error': f'Unknown chart type: {chart_type}'}), 400

        return _render_chart_html(fig)
    except Exception:
        logger.error('Failed to generate chart', exc_info=True)
        return jsonify({'error': 'Failed to generate chart'}), 500
