import copy
import os
from collections import defaultdict
from typing import Any, Dict, List, Optional

from evalscope.api.benchmark import BenchmarkMeta, DataAdapter, DefaultDataAdapter
from evalscope.api.dataset import (
    DatasetDict,
    LocalDataLoader,
    Sample,
    load_local_file_dataset,
    resolve_snapshot_or_local_path,
)
from evalscope.api.evaluator import TaskState
from evalscope.api.metric.scorer import AggScore, SampleScore
from evalscope.api.registry import get_benchmark, register_benchmark
from evalscope.config import TaskConfig
from evalscope.constants import DataCollection, Tags
from evalscope.report.generator import ReportGenerator
from evalscope.report.report import Report
from evalscope.utils.logger import get_logger

logger = get_logger()

SAMPLE_COLUMNS = [
    'task_type',
    'categories',
    'dataset_name',
    'subset_name',
    'tags',
    'sample_id',
    'metric',
    'score',
    'sample_weight',
]
"""Columns of the per-sample aggregation frame, declared so an all-excluded run still has them."""


@register_benchmark(
    BenchmarkMeta(
        name=DataCollection.NAME,
        pretty_name='Data-Collection',
        dataset_id='',  # dataset_id need to be set
        description="""
## Overview

Data-Collection is a flexible framework for mixing multiple evaluation datasets into a unified evaluation suite. It enables comprehensive model assessment using carefully selected samples from various benchmarks.

## Task Description

- **Task Type**: Multi-Dataset Unified Evaluation
- **Input**: Mixed samples from multiple benchmark datasets
- **Output**: Aggregated scores across tasks, datasets, and categories
- **Flexibility**: Supports custom dataset collections

## Key Features

- Mix multiple benchmarks into one evaluation
- Hierarchical reporting (subset, dataset, task, tag, category levels)
- Sample-level weighting support
- Automatic adapter initialization for each dataset
- Comprehensive aggregation (micro, macro, weighted averages)

## Evaluation Notes

- Dataset must be pre-compiled as a collection
- Supports various task types (MCQ, QA, coding, etc.)
- Generates multi-level reports for detailed analysis
- See [Collection Guide](https://evalscope.readthedocs.io/en/latest/advanced_guides/collection/index.html) for usage
""",
        tags=[Tags.CUSTOM],
        metric_list=['acc'],
        eval_split='test',
        prompt_template='',
    )
)
class DataCollectionAdapter(DefaultDataAdapter):
    _FILE_SUBSET = 'test'

    def __init__(self, **kwargs):
        """
        Data adapter for collection dataset.
        """
        super().__init__(**kwargs)

    def load_dataset(self) -> DatasetDict:
        """Reuse the collection loaded for identity resolution, including its member adapters."""
        if self.test_dataset is None:
            return super().load_dataset()
        return self.test_dataset

    def evaluation_dependencies(self) -> Dict[str, DataAdapter]:
        """Discover the effective child adapters before the collection cache is validated."""
        self.load_dataset()
        return self.dataset_adapters

    def evaluation_local_files(self) -> List[str]:
        """Find the compiled JSONL selected for evaluation.

        ``load()`` resolves this collection with ``allow_file_pattern='*.jsonl'``,
        so no other local format is read and none needs to identify the run.
        """
        if not os.path.isdir(self.dataset_id):
            return super().evaluation_local_files()
        path = LocalDataLoader.find_file(self.dataset_id, self._FILE_SUBSET, self.eval_split, '.jsonl')
        return [path] if path is not None and os.path.isfile(path) else []

    def load(self):
        dataset_path = resolve_snapshot_or_local_path(self, allow_file_pattern='*.jsonl', allow_local_file=True)
        dataset = load_local_file_dataset(
            adapter=self,
            dataset_path=dataset_path,
            subset=self._FILE_SUBSET,
            split=self.eval_split,
            sample_fields=self.record_to_sample,
            limit=self.limit,
            repeats=self.repeats,
            shuffle=self.shuffle,
        )

        test_dataset = DatasetDict({self.default_subset: dataset})

        return test_dataset, None

    def record_to_sample(self, record: Dict[str, Any]) -> Sample:
        """
        Convert a data record to a Sample object. Every record is a DatasetEntry.

        Args:
            record (Dict[str, Any]): Input data record.

        Returns:
            Sample: Sample object with input, target, and metadata.
        """
        from evalscope.collections import DatasetEntry

        entry = DatasetEntry.model_validate(record)
        sample = Sample.model_validate(entry.prompt)

        record_without_prompt = copy.deepcopy(record)
        del record_without_prompt['prompt']
        sample.metadata[DataCollection.INFO] = record_without_prompt  # keep all metadata
        return sample

    def _post_process_samples(self):
        """Post process of each sample"""
        self._initialize_adapters()

    def _initialize_adapters(self):
        """Init adapters for each dataset and create dataset id map"""
        self.dataset_adapters: Dict[str, DataAdapter] = {}
        self.dataset_name_map = defaultdict(lambda: defaultdict(list))

        # Iterate through each sample in the dataset
        dataset = self.test_dataset[self.default_subset]
        for sample in dataset:
            collection_info = sample.metadata.get(DataCollection.INFO, {})
            dataset_name = collection_info.get('dataset_name', '')
            subset_name = collection_info.get('subset_name', '')
            # create id mapping
            self.dataset_name_map[dataset_name][subset_name].append(sample.id)

            # Initialize dataset adapter
            if dataset_name not in self.dataset_adapters:
                config = copy.deepcopy(self._task_config)
                adapter = get_benchmark(dataset_name, config=config)
                if adapter.aggregation == 'bayes_at_n':
                    raise ValueError('Bayes@N does not support dataset collections; evaluate one subset directly.')
                self.dataset_adapters[dataset_name] = adapter

    def _get_adapter(self, metadata: Dict[str, Any]) -> DataAdapter:
        collection_info = metadata.get(DataCollection.INFO, {})
        dataset_name = collection_info.get('dataset_name', '')
        return self.dataset_adapters.get(dataset_name)

    def run_inference(self, model, sample, output_dir, **kwargs) -> TaskState:
        data_adapter = self._get_adapter(sample.metadata)
        if not data_adapter:
            raise ValueError(f'No data adapter found for sample: {sample}')

        return data_adapter.run_inference(model, sample, output_dir, **kwargs)

    def calculate_metrics(self, task_state) -> SampleScore:
        data_adapter = self._get_adapter(task_state.metadata)
        if not data_adapter:
            raise ValueError(f'No data adapter found for task state: {task_state}')

        return data_adapter.calculate_metrics(task_state)

    def aggregate_scores(self, sample_scores: List[SampleScore]):
        # Build sample-level dataframe (includes per-sample weight)
        df = self._build_sample_dataframe(sample_scores)

        # Compute all reports from sample-level data; macro is hierarchical where applicable
        subset_report_df = self._group_and_compute(df, ['task_type', 'dataset_name', 'subset_name'])
        # Only keep micro_avg. for subset level (drop macro_avg. and weighted_avg.)
        subset_report_df = [
            {k: v for k, v in row.items() if k not in ('macro_avg.', 'weighted_avg.')} for row in subset_report_df
        ]  # noqa
        dataset_report_df = self._group_and_compute(df, ['task_type', 'dataset_name'], macro_child='subset_name')
        task_report_df = self._group_and_compute(df, ['task_type'], macro_child='subset_name')
        tag_report_df = self._build_tag_level_report(df)
        category_report_df = self._build_category_level_report(df)

        report_dict = {
            'subset_level': subset_report_df,
            'dataset_level': dataset_report_df,
            'task_level': task_report_df,
            'tag_level': tag_report_df,
            'category_level': category_report_df,
            'df': df,
        }
        return report_dict

    def generate_report(self, scores, model_name, output_dir, **kwargs) -> Report:
        import json

        from tabulate import tabulate

        df_dict = scores[self.default_subset]
        detailed_dict = {}
        # Log all levels as pretty tables
        for level, data_item in df_dict.items():
            if level == 'df':
                continue
            table = tabulate(data_item, headers='keys', tablefmt='simple_grid', showindex=False)
            detailed_dict[level] = data_item
            logger.info(f'{level} Report:\n{table}')

        # Save detailed report dataframe as JSON
        with open(os.path.join(output_dir, DataCollection.REPORT_NAME), 'w') as f:
            json.dump(detailed_dict, f, indent=2)

        report = ReportGenerator.gen_collection_report(df_dict['df'], self.name, model_name)
        return report

    # ---------------------------------------------------------------------
    # Aggregation helpers
    # ---------------------------------------------------------------------

    def _build_sample_dataframe(self, sample_scores: List[SampleScore]):
        """Convert sample scores into a flat dataframe used for all aggregations."""
        import pandas as pd

        records: List[Dict[str, Any]] = []
        for sample_score in sample_scores:
            collection_info = sample_score.sample_metadata[DataCollection.INFO]
            main_score = sample_score.score.main_value
            main_metric = sample_score.score.main_score_name
            sample_weight = float(collection_info.get('weight', 1.0))

            # A sample whose judge review was unusable has no value and no main score; it is
            # excluded from every aggregate rather than counted as 0.
            if main_score is None:
                continue

            # Each row represents one sample
            records.append(
                {
                    'task_type': collection_info['task_type'],
                    'categories': tuple(collection_info['categories']),
                    'dataset_name': collection_info['dataset_name'],
                    'subset_name': collection_info['subset_name'],
                    'tags': collection_info['tags'],
                    'sample_id': sample_score.sample_id,
                    'metric': main_metric,
                    'score': main_score,
                    'sample_weight': sample_weight,
                }
            )
        # NOTE: All sample weights are assumed (as per new requirement) to sum to ~1 globally.
        # The columns are declared so that an all-excluded run still yields a frame every groupby
        # and the report generator can read, rather than a column-less frame that raises KeyError.
        return pd.DataFrame(records, columns=SAMPLE_COLUMNS)

    def _group_and_compute(self, df, group_cols, macro_child: Optional[str] = None):
        """
        Generic aggregation using per-sample weights.
        - weighted_avg.: sum(score * sample_weight) / sum(sample_weight) (fallback to unweighted mean)
        - micro_avg.: unweighted mean over samples in the group
        - macro_avg.: mean of child-group micro_avg. if macro_child provided (hierarchical),
                      otherwise equals micro_avg.
        """
        import pandas as pd

        rows = []
        grouped = df.groupby(group_cols)
        for keys, g in grouped:
            if not isinstance(keys, tuple):
                keys = (keys,)
            base = {col: key for col, key in zip(group_cols, keys)}

            scores = g['score']
            # Use provided sample weights if present; otherwise default to 1.0
            weights = g['sample_weight'] if 'sample_weight' in g.columns else pd.Series([1.0] * len(g), index=g.index)
            total_w = float(weights.sum())

            if total_w == 0.0:
                weighted = float(scores.mean())
            else:
                weighted = float((scores * weights).sum() / total_w)

            micro = float(scores.mean())

            # Hierarchical macro: average of child group micro means (e.g., subsets under a dataset)
            if macro_child and (macro_child in g.columns) and (macro_child not in group_cols):
                # A member is a (dataset, subset) pair: many datasets name their only subset 'default'.
                child_groups = g.groupby(['dataset_name', macro_child])
                child_micros = [float(cg['score'].mean()) for _, cg in child_groups]
                macro = float(pd.Series(child_micros).mean()) if child_micros else micro
            else:
                macro = micro

            base['micro_avg.'] = round(micro, 4)
            base['macro_avg.'] = round(macro, 4)
            base['weighted_avg.'] = round(weighted, 4)
            base['count'] = int(len(g))
            rows.append(base)

        rows_sorted = sorted(rows, key=lambda r: r['count'], reverse=True)
        return rows_sorted

    def _build_tag_level_report(self, df):
        """
        Tag-level report using per-sample weights.
        Macro is the mean of subset-level micro averages.
        """
        df_exploded = df.explode('tags')
        return self._group_and_compute(df_exploded, ['tags'], macro_child='subset_name')

    def _build_category_level_report(self, df):
        """
        Category-level hierarchical aggregation using sample-level weights.
        Macro is the mean of subset-level micro averages.
        """
        if df.empty:
            # No sample means no category depth to expand, and grouping on no column raises.
            return []
        df_categories = df.copy()
        max_depth = df_categories['categories'].apply(len).max()
        for level in range(max_depth):
            col = f'category{level}'
            df_categories[col] = df_categories['categories'].apply(lambda x, i=level: x[i] if len(x) > i else '')
        category_cols = [f'category{level}' for level in range(max_depth)]
        return self._group_and_compute(df_categories, category_cols, macro_child='subset_name')
