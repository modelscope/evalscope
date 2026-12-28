"""
Visualization utilities for report chart generation.
"""

from typing import List

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from evalscope.constants import DEFAULT_BAR_WIDTH, PLOTLY_THEME, DataCollection
from evalscope.report import Report, ReportKey, get_data_frame
from evalscope.report.data_frames import get_quality_metric_df
from evalscope.utils.logger import get_logger

logger = get_logger()


def plot_single_report_scores(df: pd.DataFrame):
    if df is None or df.empty:
        return None
    logger.debug(f'df: \n{df}')
    plot = px.bar(
        df,
        x=ReportKey.dataset_name,
        y=ReportKey.score,
        text=ReportKey.display_score,
        custom_data=[ReportKey.metric_name, ReportKey.raw_score],
    )

    width = DEFAULT_BAR_WIDTH if len(df[ReportKey.dataset_name]) <= 5 else None
    plot.update_traces(
        width=width,
        textposition='outside',
        hovertemplate='%{x}<br>%{customdata[0]}: %{text}<br>Quality: %{y:.3f}<extra></extra>',
    )
    plot.update_layout(uniformtext_minsize=12, uniformtext_mode='hide', yaxis=dict(range=[0, 1]), template=PLOTLY_THEME)
    return plot


def plot_single_report_sunburst(report_list: List[Report]):
    if report_list[0].name == DataCollection.NAME:
        df = get_data_frame(report_list=report_list)
        categories = sorted([i for i in df.columns if i.startswith(ReportKey.category_prefix)])
        path = categories + [ReportKey.subset_name]
    else:
        df = get_data_frame(report_list=report_list, flatten_metrics=False)
        categories = sorted([i for i in df.columns if i.startswith(ReportKey.category_prefix)])
        path = [ReportKey.dataset_name] + categories + [ReportKey.subset_name]

    if df.empty:  # NOTE: a report with no metrics yields a frame without columns
        return None

    df = get_quality_metric_df(report_list, df)
    logger.debug(f'df: \n{df}')
    df[categories] = df[categories].fillna('default')  # NOTE: fillna for empty categories
    df = df[df[ReportKey.num] > 0]  # NOTE: filter out zero-num rows to avoid ZeroDivisionError in plotly
    if df.empty:
        return None

    plot = px.sunburst(
        df,
        path=path,
        values=ReportKey.num,
        color=ReportKey.score,
        custom_data=[ReportKey.metric_name, ReportKey.display_score, ReportKey.raw_score],
        color_continuous_scale='RdYlGn',  # see https://plotly.com/python/builtin-colorscales/
        color_continuous_midpoint=np.average(df[ReportKey.score], weights=df[ReportKey.num])
        if df[ReportKey.num].sum() > 0
        else df[ReportKey.score].mean(),
        template=PLOTLY_THEME,
        maxdepth=4,
    )
    plot.update_traces(
        insidetextorientation='radial',
        hovertemplate='%{label}<br>%{customdata[0]}: %{customdata[1]}<br>Quality: %{color:.3f}<extra></extra>',
    )
    plot.update_layout(margin=dict(t=10, l=10, r=10, b=10), coloraxis=dict(cmin=0, cmax=1), height=600)
    return plot


def plot_single_dataset_scores(df: pd.DataFrame):
    if df is None or df.empty:
        return None
    plot = px.bar(
        df,
        x=df[ReportKey.metric_name],
        y=df[ReportKey.score],
        color=df[ReportKey.subset_name],
        text=ReportKey.display_score,
        custom_data=[ReportKey.raw_score],
        barmode='group',
    )

    width = 0.2 if len(df[ReportKey.subset_name]) <= 3 else None
    plot.update_traces(
        width=width,
        textposition='outside',
        hovertemplate='%{x}<br>%{fullData.name}: %{text}<br>Quality: %{y:.3f}<extra></extra>',
    )
    plot.update_layout(uniformtext_minsize=12, uniformtext_mode='hide', yaxis=dict(range=[0, 1]), template=PLOTLY_THEME)
    return plot


def plot_multi_report_radar(df: pd.DataFrame) -> go.Figure | None:
    """Plot only datasets shared by all models in the comparison frame."""
    if df is None or df.empty:
        return None

    grouped = df.groupby(ReportKey.model_name)
    common_datasets = set.intersection(*[set(group[ReportKey.dataset_name]) for _, group in grouped])
    if not common_datasets:
        return None

    fig = go.Figure()
    for model_name, group in grouped:
        common_group = group[group[ReportKey.dataset_name].isin(common_datasets)]
        fig.add_trace(
            go.Scatterpolar(
                r=common_group[ReportKey.score],
                theta=common_group[ReportKey.dataset_name],
                name=model_name,
                fill='toself',
                customdata=common_group[[ReportKey.metric_name, ReportKey.display_score]],
                hovertemplate=(
                    '%{theta}<br>%{customdata[0]}: %{customdata[1]}<br>Quality: %{r:.3f}<extra>%{fullData.name}</extra>'
                ),
            )
        )

    fig.update_layout(
        template=PLOTLY_THEME,
        polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
        margin=dict(t=20, l=20, r=20, b=20),
    )
    return fig


def plot_multi_report_bars(quality_df: pd.DataFrame) -> go.Figure | None:
    """Group scores by model on the quality scale while keeping native metric labels."""
    if quality_df.empty:
        return None
    color_seq = ['#816DF8', '#0F9C7E', '#fbbf24', '#a78bfa', '#63b3ed']
    fig = px.bar(
        quality_df,
        x=ReportKey.model_name,
        y=ReportKey.score,
        color=ReportKey.dataset_name,
        barmode='group',
        text=ReportKey.display_score,
        custom_data=[ReportKey.metric_name, ReportKey.raw_score],
        color_discrete_sequence=color_seq,
    )
    fig.update_traces(
        textposition='outside',
        hovertemplate=('%{x}<br>%{customdata[0]}: %{text}<br>Quality: %{y:.3f}<extra>%{fullData.name}</extra>'),
    )
    fig.update_layout(
        template=PLOTLY_THEME,
        uniformtext_minsize=12,
        uniformtext_mode='hide',
        yaxis=dict(range=[0, 1]),
        margin=dict(t=20, l=20, r=20, b=20),
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
    )
    return fig


def plot_score_histogram(pred_df: pd.DataFrame) -> go.Figure | None:
    """Show the distribution of normalized sample scores when present."""
    if pred_df is None or pred_df.empty or 'NScore' not in pred_df.columns:
        return None
    fig = px.histogram(
        pred_df,
        x='NScore',
        nbins=20,
        color_discrete_sequence=['#816DF8'],
    )
    fig.update_layout(
        template=PLOTLY_THEME,
        xaxis_title='Score',
        yaxis_title='Count',
        margin=dict(t=20, l=20, r=20, b=20),
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
    )
    return fig
