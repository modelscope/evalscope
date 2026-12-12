from typing import TYPE_CHECKING, Dict, List, Optional, Tuple

import pandas as pd
from pandas import DataFrame

from evalscope.api.metric.semantics import MetricDirection, MetricIdentity, MetricSelector
from evalscope.constants import DataCollection
from evalscope.metrics.semantics import get_semantics_resolver
from evalscope.metrics.semantics.naming import canonicalize_producer_identity
from evalscope.metrics.semantics.primary import (
    PrimarySelection,
    PrimarySelectionStatus,
    select_primary,
    withhold_unscored_primary,
)
from evalscope.metrics.semantics.resolver import AUDIT_MESSAGE_PREFIX
from evalscope.report.report import Category, Metric, Report, Subset
from evalscope.utils import get_logger

logger = get_logger()

if TYPE_CHECKING:
    from evalscope.api.benchmark import DataAdapter
    from evalscope.api.metric import AggScore
    from evalscope.api.metric.semantics import MetricSemantics


def _binary_mean_fields(rows: DataFrame) -> dict[str, int | float]:
    """Pool exact success counts before rounding the published score."""
    scored = rows.loc[rows['num'] > 0]
    total = int(scored['num'].sum())
    if not total:
        return {}
    correct = int(scored['num_correct'].sum())
    return {'score': correct / total, 'num_correct': correct}


class ReportGenerator:
    @staticmethod
    def gen_collection_report(
        df: DataFrame,
        all_dataset_name: str,
        model_name: str,
    ) -> Report:
        """Build a collection report."""
        resolver = get_semantics_resolver()
        metrics_list = []
        for metric_name, group_metric in df.groupby('metric', sort=False):
            categories = []
            for category_name, group_category in group_metric.groupby('categories'):
                subsets = []
                for (dataset_name, subset_name), group_subset in group_category.groupby(
                    ['dataset_name', 'subset_name']
                ):
                    avg_score = group_subset['score'].mean()
                    num = group_subset['score'].count()
                    subsets.append(Subset(name=f'{dataset_name}/{subset_name}', score=float(avg_score), num=int(num)))
                categories.append(Category(name=category_name, subsets=subsets))
            identity = canonicalize_producer_identity(metric_name, 'mean')
            semantics = resolver.resolve(all_dataset_name, identity).semantics
            metrics_list.append(Metric(identity=identity, categories=categories, semantics=semantics))

        # A collection reporting exactly one scored metric does carry a conclusion, so it goes
        # through the same selection policy as any other report. Several scored metrics is not an
        # authoring error here: a collection aggregates arbitrary datasets and has no adapter that
        # could declare which one wins.
        selection = select_primary(
            [metric.identity for metric in metrics_list],
            {metric.identity.key: metric.semantics for metric in metrics_list},
            None,
        )
        unavailable_reason = selection.unavailable_reason
        if selection.status is PrimarySelectionStatus.AMBIGUOUS:
            unavailable_reason = (
                'The collection contains multiple scored metrics, so no single primary metric is selected.'
            )
        primary_identity, unavailable_reason = withhold_unscored_primary(
            selection.identity, unavailable_reason, {metric.identity.key for metric in metrics_list if metric.num > 0}
        )
        return Report(
            name=DataCollection.NAME,
            metrics=metrics_list,
            dataset_name=all_dataset_name,
            model_name=model_name,
            primary_metric_identity=primary_identity,
            primary_metric_unavailable_reason=unavailable_reason,
        )

    @staticmethod
    def generate_report(
        score_dict: Dict[str, List['AggScore']],
        model_name: str,
        data_adapter: 'DataAdapter',
        *,
        primary_metric: Optional[MetricSelector] = None,
    ) -> Report:
        """
        Generate a report for a specific dataset based on provided subset scores.

        Args:
            score_dict: A mapping from subset names to aggregated scores.
            ```
            {
                'subset_name': [
                    AggScore(metric_name='accuracy', aggregation='mean', score=0.3389, num=100),
                    AggScore(metric_name='f1', aggregation='mean', score=0.3389, num=100),
                ],
                ...
            }
            ```
            model_name: Name written into the report.
            data_adapter: Adapter providing benchmark metadata and primary metric selection.
            primary_metric: Selector for this report. Defaults to the adapter's primary metric.
        Returns:
            Report: A structured report object containing metrics, categories, and subsets.

            >>> report = ReportGenerator.generate_report(score_dict, 'Model', data_adapter)
        """  # noqa: E501

        if len(score_dict) != 1 and any(
            score.aggregation in {'bayes_at_n', 'bayes_at_n_sd'} for scores in score_dict.values() for score in scores
        ):
            raise ValueError('Bayes@N reports support one subset; posterior SD cannot be averaged across subsets.')

        dataset_name = data_adapter.name
        category_map = data_adapter.category_map
        report_name = f'{model_name}@{dataset_name}'

        def flatten_subset() -> DataFrame:
            """
            Flatten subset score map to a DataFrame.

            Example:
                        name  score  num   categories      metric_name
            0       ARC-Easy    0.5    2    [default]  AverageAccuracy
            1  ARC-Challenge    0.5    2    [default]  AverageAccuracy
            """
            subsets = []
            for subset_name, agg_scores in score_dict.items():
                for agg_score_item in agg_scores:
                    categories = category_map.get(subset_name, ['default'])
                    identity = agg_score_item.identity

                    if isinstance(categories, str):
                        categories = [categories]
                    subsets.append(
                        dict(
                            name=subset_name,
                            score=agg_score_item.score,
                            num=agg_score_item.num,
                            num_correct=agg_score_item.num_correct,
                            metadata=agg_score_item.metadata,
                            identity_key=identity.key,
                            identity=identity,
                            categories=tuple(categories),
                        )
                    )
            df = pd.DataFrame(subsets)
            return df

        df = flatten_subset()

        if df.empty:
            raise ValueError(
                f'No scores were collected for dataset "{dataset_name}". '
                'Please check that samples are not all filtered out and that the aggregation step produces results.'
            )
        if 'identity_key' not in df.columns:
            raise KeyError(
                f'Column "identity_key" is missing from the score DataFrame for dataset "{dataset_name}". '
                f'Available columns: {list(df.columns)}'
            )

        identities = list({identity.key: identity for identity in df['identity']}.values())
        semantics_by_identity, selection = ReportGenerator._resolve_semantics(
            benchmark_name=dataset_name,
            identities=identities,
            selector=primary_metric if primary_metric is not None else data_adapter.primary_metric,
        )

        metrics_list = []
        for identity_key, group_metric in df.groupby('identity_key', sort=False):
            semantics = semantics_by_identity[identity_key]
            identity = group_metric.iloc[0]['identity']
            # A count of 1s reads as "correct" only when higher values are better, and a graded metric
            # that happens to hit only 0 and 1 in some subsets must not get counts on those rows alone.
            counts_correct = (
                semantics.direction == MetricDirection.HIGHER_IS_BETTER and group_metric['num_correct'].notna().all()
            )
            binary_mean = counts_correct and identity.aggregation == 'mean'
            categories = []
            for category_name, group_category in group_metric.groupby('categories'):
                subsets = []
                for _, row in group_category.iterrows():
                    num_correct = row['num_correct'] if counts_correct and pd.notna(row['num_correct']) else None
                    subsets.append(
                        Subset(
                            name=row['name'],
                            score=row['score'],
                            num=row['num'],
                            num_correct=num_correct,
                            metadata=row['metadata'],
                        )
                    )

                mean_fields = _binary_mean_fields(group_category) if binary_mean else {}
                categories.append(Category(name=category_name, subsets=subsets, **mean_fields))

            mean_fields = _binary_mean_fields(group_metric) if binary_mean else {}
            metric = Metric(
                identity=identity,
                categories=categories,
                semantics=semantics,
                **mean_fields,
            )
            metrics_list.append(metric)

        # ``num`` is a weight for some aggregations (corpus WER counts reference words), so a row with
        # ``num=0`` still counts as scored when it lists the samples it aggregated.
        scored_keys = {
            score.identity.key for scores in score_dict.values() for score in scores if score.num or score.ids
        }
        primary_identity, unavailable_reason = withhold_unscored_primary(
            selection.identity, None if selection.identity else selection.unavailable_reason, scored_keys
        )
        report = Report(
            name=report_name,
            metrics=metrics_list,
            dataset_name=dataset_name,
            model_name=model_name,
            dataset_description=data_adapter.description,
            dataset_pretty_name=data_adapter.pretty_name,
            primary_metric_identity=primary_identity,
            primary_metric_unavailable_reason=unavailable_reason,
        )
        return report

    @staticmethod
    def _resolve_semantics(
        benchmark_name: str,
        identities: List[MetricIdentity],
        selector: Optional[MetricSelector],
    ) -> Tuple[Dict[str, 'MetricSemantics'], PrimarySelection]:
        """Resolve the semantics of every metric this report will contain.

        An undeclared metric degrades to a diagnostic, which shows the stored value without
        claiming a direction or unit and logs where to declare it. Aggregation and dynamic axes
        are already structured in each identity, so resolution never parses a final-name string.

        Args:
            benchmark_name: Benchmark name the scores belong to.
            identities: Distinct identities emitted by aggregation.
            selector: Structured primary selector from benchmark metadata.

        Returns:
            Identity key -> semantics mapping, and the primary metric selection.

        Raises:
            ValueError: If the benchmark's own declaration makes the choice ambiguous.
        """
        resolver = get_semantics_resolver()

        semantics_by_identity: Dict[str, 'MetricSemantics'] = {}
        for identity in identities:
            resolved = resolver.resolve(benchmark_name, identity)
            resolved.log_audit_messages()
            semantics_by_identity[identity.key] = resolved.semantics
        selection = select_primary(identities, semantics_by_identity, selector)
        if selection.status in (PrimarySelectionStatus.AMBIGUOUS, PrimarySelectionStatus.DIAGNOSTIC):
            reason = selection.unavailable_reason
            if selection.status is PrimarySelectionStatus.AMBIGUOUS and selector is None:
                reason = f'{reason} Please declare BenchmarkMeta.primary_metric.'
            raise ValueError(reason)
        if selection.identity is None and selection.unavailable_reason is not None:
            logger.warning(f'{AUDIT_MESSAGE_PREFIX} {selection.unavailable_reason}')
        return semantics_by_identity, selection
