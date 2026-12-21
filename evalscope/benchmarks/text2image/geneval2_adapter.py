# Copyright (c) Alibaba, Inc. and its affiliates.
"""GenEval 2 (arXiv:2512.16853), Soft-TIFA text-to-image alignment evaluation.

The official evaluator (facebookresearch/GenEval2) asks one atomic VQA question per atom,
takes the judge's probability mass of the accepted answer variants as the soft score, and
aggregates per prompt with a geometric mean (Soft-TIFA GM). Probability scoring requires a
local transformers judge, so this adapter scores through the ``SoftTIFAScore`` metric instead
of the JSON-contract judge pipeline.
"""

import os
from typing import Any, Dict, List, Type

from evalscope.api.benchmark import BenchmarkMeta, Text2ImageAdapter
from evalscope.api.dataset import DataLoader, Dataset, DictDataLoader
from evalscope.api.metric import MetricSelector, Score
from evalscope.api.registry import get_metric, register_benchmark
from evalscope.benchmarks.text2image.corpus_aggregation import CorpusAggregationMixin
from evalscope.constants import FileConstants, HubType, Tags
from evalscope.utils.function_utils import thread_safe

_SCORER = 'SoftTIFAScore'

# The Hugging Face and ModelScope mirrors share the same test split, converted
# from the official facebookresearch/GenEval2 JSONL file to Parquet.
_HF_DATASET_ID = 'shi-labs/GenEval2'
_HF_DATASET_REVISION = 'f54cd910012a5476120ed82706fac964689eda9f'


def convert_geneval2_jsonl(path: str) -> List[Dict[str, Any]]:
    """Group the official ``geneval2_data.jsonl`` rows into prompt-level records."""
    import json

    records = []
    with open(path, encoding='utf-8') as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            records.append(
                {
                    'prompt': row['prompt'],
                    'atom_count': row.get('atom_count'),
                    'vqa_list': row.get('vqa_list') or [],
                    'skills': row.get('skills') or [],
                }
            )
    return records


@register_benchmark(
    BenchmarkMeta(
        name='geneval2',
        pretty_name='GenEval 2',
        paper_url='https://arxiv.org/abs/2512.16853',
        dataset_id=_HF_DATASET_ID,
        hf_dataset_id=_HF_DATASET_ID,
        hf_dataset_revision=_HF_DATASET_REVISION,
        description="""
## Overview

GenEval 2 measures text-to-image prompt alignment through atomic VQA questions with soft
probability scoring, addressing the benchmark drift of the original GenEval.

## Task Description

- **Task Type**: Text-to-image generation
- **Input**: A prompt decomposed into atomic visual questions
- **Output**: Image scored through Soft-TIFA over the atomic questions
- **Domain**: Object, attribute, count, position, and verb alignment skills

## Key Features

- 800 official prompts with 3-10 atoms each and per-question skill labels.
- Soft-TIFA GM: the judge's probability mass of the accepted answers, aggregated per prompt
  with a geometric mean; per-skill atomic scores are pooled corpus-level with the mean.
- By default, the adapter loads the `test` split from [shi-labs/GenEval2](https://huggingface.co/datasets/shi-labs/GenEval2)
  at revision `f54cd910012a5476120ed82706fac964689eda9f`. The [ModelScope mirror](https://modelscope.cn/datasets/evalscope/GenEval2)
  contains the same Parquet file. Both copies preserve all 800 records in the
  [original JSONL](https://github.com/facebookresearch/GenEval2/blob/a6e82d2289e8d418f27f0adee77908b07060eea3/geneval2_data.jsonl).
- GenEval 2 is available for noncommercial use under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).

## Evaluation Notes

To load the dataset from ModelScope, set `dataset_hub='modelscope'` and pass these `dataset_args` to `TaskConfig`.

```python
dataset_args = {
    'geneval2': {
        'dataset_id': 'evalscope/GenEval2',
        'dataset_revision': '0cda187f896b93abc0bee7fb5472fab54751c71e',
    }
}
```

- Scoring runs the ``SoftTIFAScore`` metric with a local transformers judge; the official
  judge is Qwen/Qwen3-VL-8B-Instruct and requires transformers >= 4.57 and a GPU runtime.
- Set `metric_list` to ``[{'SoftTIFAScore': {'aggregation': 'am'}}]`` for the
  arithmetic-mean variant of the paper.
- For offline runs or an exact official copy, point `dataset_args.dataset_id` at the
  official ``geneval2_data.jsonl`` (github.com/facebookresearch/GenEval2) and it is loaded
  in memory without any hub download.
""",
        tags=[Tags.TEXT_TO_IMAGE],
        subset_list=['default'],
        metric_list=[_SCORER],
        primary_metric=MetricSelector(name='soft_tifa_score', aggregation='mean', dimensions={'scope': 'overall'}),
        few_shot_num=0,
        train_split=None,
        eval_split='test',
        evaluation_version='v1.0',
    )
)
class Geneval2Adapter(CorpusAggregationMixin, Text2ImageAdapter):
    """Score GenEval 2 through the local Soft-TIFA VQA scorer."""

    corpus_metrics = {'soft_tifa_score': 'components'}

    def _loads_builtin_pinned_source(self, task_config) -> bool:
        """Whether the default load is the pinned Hugging Face mirror.

        True only for the built-in default source on a hub that has no mirror
        (the declared default ModelScope hub): any explicit dataset override,
        a local path, or an explicit Hugging Face hub setting loads through
        the standard resolution instead. ``effective_dataset_source`` and
        ``load_subset`` share this predicate so the persisted spec and the
        actual load can never disagree.
        """
        return (
            self.dataset_id == _HF_DATASET_ID
            and not os.path.exists(self.dataset_id)
            and task_config.dataset_hub != HubType.HUGGINGFACE
        )

    def effective_dataset_source(self, task_config) -> tuple:
        """Report the hub/revision the default load actually uses (issue #2389 review).

        The built-in source is loaded from the pinned Hugging Face mirror even
        though the declared hub is ModelScope; the persisted spec must carry
        those effective values or a mirror revision change would be invisible
        to the cache fingerprint.
        """
        if self._loads_builtin_pinned_source(task_config):
            source = self.benchmark_meta.dataset_source
            return (
                source.resolve_dataset_id(HubType.HUGGINGFACE),
                HubType.HUGGINGFACE,
                source.resolve_revision(HubType.HUGGINGFACE),
            )
        return super().effective_dataset_source(task_config)

    def load_subset(self, subset: str, data_loader: Type[DataLoader]) -> Dataset:
        """Load through the shared dataset loader, honoring explicit dataset overrides.

        The built-in source uses the pinned Hugging Face revision during loading
        — the same predicate drives ``effective_dataset_source``, so the
        persisted spec and the actual load stay consistent. An explicit mirror
        such as ``evalscope/GenEval2`` uses the configured hub and revision. A
        local ``geneval2_data.jsonl`` is converted in memory.
        """
        if os.path.isfile(self.dataset_id) and self.dataset_id.lower().endswith('.jsonl'):
            return DictDataLoader(
                dict_list=convert_geneval2_jsonl(self.dataset_id),
                subset=subset,
                sample_fields=self.record_to_sample,
                limit=self.limit,
                repeats=self.repeats,
                shuffle=self.shuffle,
                seed=self.seed,
                filter_func=self.sample_filter,
            ).load()
        if self._loads_builtin_pinned_source(self._task_config):
            # Built-in default source: resolve the pinned Hugging Face mirror
            # through the standard base flow so id/hub/revision all match the
            # actual load.
            with self._temporary_attribute('dataset_hub', HubType.HUGGINGFACE):
                return super().load_subset(subset, data_loader)

        # An explicit dataset override or an explicit Hugging Face hub: load
        # exactly what the standard resolution selects.
        return super().load_subset(subset, data_loader)

    @thread_safe
    def match_score(self, original_prediction: str, filtered_prediction: str, reference: str, task_state) -> Score:
        """Score the generated image against the sample's atomic questions in metadata."""
        from evalscope.constants import ScoreStatus
        from evalscope.utils.logger import get_logger

        logger = get_logger()
        meta = task_state.metadata or {}
        image_path = meta.get(FileConstants.IMAGE_PATH, original_prediction)
        if isinstance(task_state.input, list) and task_state.input:
            prompt = task_state.input[0].content
        else:
            prompt = task_state.input

        score = Score(prediction=image_path, extracted_prediction=image_path)
        for metric in self.metric_list:
            metric_name = ''
            try:
                if isinstance(metric, str):
                    metric_name = metric
                elif isinstance(metric, dict):
                    metric_name = list(metric.keys())[0]
                else:
                    continue
                metric_args = self.get_metric_args(metric_name)
                metric_cls = get_metric(metric_name)
                metric_func = metric_cls(**metric_args)
                if metric_name == _SCORER:
                    # SoftTIFA needs the sample metadata (vqa_list/skills), not the prompt.
                    metric_score = metric_func(image_path, meta)
                else:
                    # T2IMetric.__call__ already reduces apply()'s list to the single-sample
                    # value (float or per-metric component dict); do not index it again.
                    metric_score = metric_func(image_path, prompt)
                self._record_metric_result(score, metric_name, metric_score)
            except Exception as error:  # noqa: BLE001
                logger.error(f'Error calculating metric {metric}: {error}')
                if metric_name == _SCORER:
                    # Excluded, never silently scored 0: the corpus aggregation needs real counts.
                    score.status = ScoreStatus.EXCLUDED
                    score.explanation = f'SoftTIFAScore failed: {error}'
                    score.metadata.setdefault('metric_errors', {})['soft_tifa_score'] = str(error)
                else:
                    self._record_metric_result(score, self.canonical_metric_name(metric_name), 0)
        return score
