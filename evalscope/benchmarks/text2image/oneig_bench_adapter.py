# Copyright (c) Alibaba, Inc. and its affiliates.
"""OneIG-Bench adapter (SJTU/StepFun, arXiv:2506.07977).

Implements the Alignment and Text dimensions of the official evaluator; the Reasoning,
Style and Diversity dimensions require dedicated encoder weights (LLM2CLIP, CSD,
StyleEncoder, DreamSim) and are left for a follow-up.
"""

import ast
import csv
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Type

from evalscope.api.benchmark import BenchmarkMeta, Text2ImageAdapter
from evalscope.api.dataset import DataLoader, Dataset, LocalDataLoader, Sample, download_dataset_file
from evalscope.api.metric import AggScore, MetricSelector, SampleScore
from evalscope.api.registry import register_benchmark
from evalscope.benchmarks.text2image.corpus_aggregation import CorpusAggregationMixin
from evalscope.constants import HubType, Tags
from evalscope.utils.logger import get_logger

logger = get_logger()

ALIGNMENT_CLASSES = ('anime', 'human', 'object')
TEXT_CLASS = 'text'
CATEGORY_BY_CLASS = {
    'anime': 'Anime_Stylization',
    'human': 'Portrait',
    'object': 'General_Object',
    'text': 'Text_Rendering',
}
LANGUAGE_SUFFIX = {'en': '', 'zh': '_zh'}


def load_alignment_questions(qd_path: str, class_item: str, language: str) -> Dict[str, Dict[str, Any]]:
    """Load one official Q_D json: prompt id -> question/dependency metadata."""
    with open(qd_path, encoding='utf-8') as f:
        raw = json.load(f)
    normalized = {}
    for prompt_id, item in raw.items():
        question = item['question'] if isinstance(item['question'], dict) else json.loads(item['question'])
        dependency = item['dependency'] if isinstance(item['dependency'], dict) else json.loads(item['dependency'])
        normalized[prompt_id] = {
            'question': {int(qid): text for qid, text in question.items()},
            'dependency': {int(qid): [int(p) for p in parents] for qid, parents in dependency.items()},
        }
    return normalized


def build_oneig_records(
    csv_path: str, qd_by_class: Dict[str, Dict[str, Dict[str, Any]]], text_gt: Dict[str, List[str]], language: str
) -> List[Dict[str, Any]]:
    """Join the prompt CSV with the alignment questions and text ground truth.

    Records for the supported dimensions carry a ``dimension`` field ('alignment' or
    'text') and the per-dimension target payload; prompts of unsupported dimensions
    (Reasoning/Style/Diversity) are skipped.
    """
    records = []
    with open(csv_path, encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        prompt_id = row['id']
        class_name = row['category']
        class_item = next((c for c, mapped in CATEGORY_BY_CLASS.items() if mapped == class_name), None)
        if class_item in qd_by_class and prompt_id in qd_by_class[class_item]:
            metadata = qd_by_class[class_item][prompt_id]
            questions = [
                {
                    'proposition_id': qid,
                    'question': text,
                    'dependency': metadata['dependency'].get(qid, [0]),
                    'category_broad': 'alignment',
                    'category_detailed': 'alignment',
                }
                for qid, text in sorted(metadata['question'].items())
            ]
            records.append(
                {
                    'item_id': f'{class_item}_{prompt_id}',
                    'prompt': row.get('prompt_en') or row.get('prompt_cn') or row.get('prompt', ''),
                    'dimension': 'alignment',
                    'category': f'{language}_{class_item}',
                    'questions': questions,
                }
            )
        elif class_item == TEXT_CLASS and prompt_id in text_gt:
            records.append(
                {
                    'item_id': f'text_{prompt_id}',
                    'prompt': row.get('prompt_en') or row.get('prompt_cn') or row.get('prompt', ''),
                    'dimension': 'text',
                    'category': f'{language}_text',
                    'text_content': text_gt[prompt_id],
                }
            )
    return records


@register_benchmark(
    BenchmarkMeta(
        name='oneig_bench',
        pretty_name='OneIG-Bench',
        paper_url='https://arxiv.org/abs/2506.07977',
        dataset_id='evalscope/OneIG-Bench',
        description="""
## Overview

OneIG-Bench (SJTU/StepFun, arXiv:2506.07977, NeurIPS 2025 D&B) evaluates text-to-image
models on 1,120 English and Chinese prompts across anime/stylization, portrait, general
object, text rendering and knowledge/reasoning scenes.

## Task Description

- **Task Type**: Text-to-image generation
- **Input**: Prompt (English or Chinese)
- **Output**: Image scored per dimension through the official evaluator protocols
- **Domain**: Multi-dimensional text-to-image alignment, text rendering and reasoning

## Key Features

- **Alignment** (anime / portrait / object classes): atomic yes/no questions with
  dependency structure answered by a vision judge; exact 'Yes' matching, dependency
  propagation, per-prompt mean as in the official evaluator.
- **Text** (text rendering class): the transcribed text is compared with the ground-truth
  fragments; the official composite 1 - min(MAX_ED, ED) * (1 - CR) * (1 - WAC) / MAX_ED is
  computed from corpus-aggregated ED / CR / WAC (MAX_ED is 100 for English and 50 for
  Chinese).

## Evaluation Notes

- The Reasoning, Style and Diversity dimensions require dedicated encoder weights
  (LLM2CLIP, CSD, StyleEncoder, DreamSim) and are not part of this adapter.
- A vision judge defaults to qwen3.8-flash on DashScope (set DASHSCOPE_API_KEY); the
  official evaluator uses Qwen2.5-VL-7B locally, so numbers across judges are not directly
  comparable. API failures are excluded rather than scored zero.
""",
        tags=[Tags.TEXT_TO_IMAGE],
        subset_list=['en', 'zh'],
        metric_list=['OneIGAlignmentScore', 'OneIGTextScore'],
        primary_metric=MetricSelector(
            name='oneig_alignment_score', aggregation='mean', dimensions={'scope': 'overall'}
        ),
        few_shot_num=0,
        train_split=None,
        eval_split='test',
        evaluation_version='v1.0',
    )
)
class OneIGBenchAdapter(CorpusAggregationMixin, Text2ImageAdapter):
    corpus_metrics = {'oneig_text_score': 'components'}

    def aggregate_scores(self, sample_scores: List[SampleScore]) -> List[AggScore]:
        from evalscope.metrics.vision.oneig_scoring import text_composite_score

        aggregates = super().aggregate_scores(sample_scores)
        # Compose the official Text score directly from the per-sample corpus counts:
        # ED is an internal accumulator (its raw distance does not fit the bounded ratio
        # semantics of a report row), CR / WAC keep their corpus-aggregated component rows.
        max_edit_distances = []
        ed_numerator = 0.0
        ed_denominator = 0
        cr_numerator = 0.0
        cr_denominator = 0
        for sample in sample_scores:
            if not sample.score.status.is_usable:
                continue
            metric_metadata = (sample.score.metadata or {}).get('metric_metadata', {}).get('oneig_text_score', {})
            counts = metric_metadata.get('corpus_counts', {}).get('components', {})
            if 'ed' in counts:
                ed_numerator += counts['ed']['numerator']
                ed_denominator += counts['ed']['denominator']
            if 'cr' in counts:
                cr_numerator += counts['cr']['numerator']
                cr_denominator += counts['cr']['denominator']
            if metric_metadata.get('max_edit_distance') is not None:
                max_edit_distances.append(metric_metadata['max_edit_distance'])
        if ed_denominator > 0 and cr_denominator > 0 and max_edit_distances:
            ed_mean = ed_numerator / ed_denominator
            cr = cr_numerator / cr_denominator
            wac = next(
                (
                    aggregate.score
                    for aggregate in aggregates
                    if aggregate.metric_name == 'oneig_text_score'
                    and (aggregate.dimensions or {}).get('component') == 'wac'
                ),
                0.0,
            )
            composite = text_composite_score(ed_mean, cr, wac, max_edit_distances[0])
            aggregates.append(
                AggScore(
                    metric_name='oneig_text_score',
                    aggregation='mean',
                    dimensions={'scope': 'overall'},
                    score=composite,
                    num=len(max_edit_distances),
                    ids=[],
                )
            )
        return aggregates

    def load_subset(self, subset: str, data_loader: Type[DataLoader]) -> Dataset:
        """Assemble prompt-level records from the official CSV, Q_D questions and text GT.

        A local directory dataset (default_test.jsonl) loads through the standard flow;
        otherwise the official files are downloaded per language and joined.
        """
        if os.path.isdir(self.dataset_id):
            return super().load_subset(subset, data_loader)
        if self.dataset_hub == HubType.MODELSCOPE and self.dataset_id == 'evalscope/OneIG-Bench':
            return super().load_subset(subset, data_loader)
        if self.eval_split != 'test' or subset not in LANGUAGE_SUFFIX:
            raise ValueError('OneIG-Bench provides the test split for en and zh only.')
        language = subset
        suffix = LANGUAGE_SUFFIX[language]
        csv_source = download_dataset_file(
            self.dataset_id,
            'OneIG-Bench-ZH.csv' if language == 'zh' else 'OneIG-Bench.csv',
            data_source=self.dataset_hub,
            revision=self.dataset_revision,
            cache_dir=self.dataset_dir,
            force_redownload=self.force_redownload,
        )
        qd_by_class = {}
        for class_item in ALIGNMENT_CLASSES:
            qd_source = download_dataset_file(
                self.dataset_id,
                f'Q_D/{class_item}{suffix}.json',
                data_source=self.dataset_hub,
                revision=self.dataset_revision,
                cache_dir=self.dataset_dir,
                force_redownload=self.force_redownload,
            )
            qd_by_class[class_item] = load_alignment_questions(qd_source, class_item, language)
        text_gt_source = download_dataset_file(
            self.dataset_id,
            f'text_content{suffix}.csv',
            data_source=self.dataset_hub,
            revision=self.dataset_revision,
            cache_dir=self.dataset_dir,
            force_redownload=self.force_redownload,
        )
        text_gt = {}
        with open(text_gt_source, encoding='utf-8') as f:
            for row in csv.DictReader(f):
                fragments = row.get('text_content', '[]')
                # The official CSV stores a Python repr of the fragment list (single
                # quotes), not JSON.
                fragments = ast.literal_eval(fragments) if fragments.startswith('[') else [fragments]
                text_gt[row['id']] = [str(fragment) for fragment in fragments]
        records = build_oneig_records(csv_source, qd_by_class, text_gt, language)
        converted = Path(csv_source).with_suffix(f'.{language}.prompts.jsonl')
        with open(converted, 'w', encoding='utf-8', newline='\n') as f:
            for record in records:
                f.write(json.dumps(record, ensure_ascii=False) + '\n')
        return LocalDataLoader(
            data_id_or_path=str(converted),
            split=self.eval_split,
            subset=subset,
            sample_fields=self.record_to_sample,
            limit=self.limit,
            repeats=self.repeats,
            shuffle=self.shuffle,
            seed=self.seed,
            filter_func=self.sample_filter,
        ).load()

    def record_to_sample(self, record: Dict[str, Any]) -> Sample:
        """Records carry the prompt plus the per-dimension target payload."""
        sample = super().record_to_sample(record)
        if record.get('dimension') == 'alignment':
            sample.target = json.dumps(record.get('questions', []), ensure_ascii=False)
        elif record.get('dimension') == 'text':
            sample.target = json.dumps(record.get('text_content', []), ensure_ascii=False)
        return sample
