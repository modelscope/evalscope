from typing import List

from evalscope.api.benchmark import AudioLanguageAdapter, BenchmarkMeta
from evalscope.api.dataset import Sample
from evalscope.api.evaluator import TaskState
from evalscope.api.messages import ChatMessageUser, ContentAudio, ContentText
from evalscope.api.metric.scorer import AggScore, SampleScore, Score
from evalscope.api.registry import register_benchmark
from evalscope.constants import Tags
from evalscope.utils.import_utils import check_import
from evalscope.utils.io_utils import bytes_to_base64
from evalscope.utils.logger import get_logger

logger = get_logger()


@register_benchmark(
    BenchmarkMeta(
        name='torgo',
        pretty_name='TORGO',
        dataset_id='extraordinarylab/torgo',
        # Use the same two shards on both hubs. The newer export lacks transcript and intelligibility.
        dataset_revision='80c98c9bd119b303572cb49e5adfce9dee2df79c',
        hf_dataset_id='extraordinarylab/torgo',
        hf_dataset_revision='2945dcd2dfc28908daaaf7385ad25e2285ad743e',
        tags=[Tags.AUDIO, Tags.SPEECH_RECOGNITION],
        description="""
## Overview

TORGO is a specialized database of dysarthric speech designed for evaluating ASR systems on speakers with motor speech disorders. It contains aligned acoustic and articulatory data from speakers with cerebral palsy (CP) or amyotrophic lateral sclerosis (ALS).

## Task Description

- **Task Type**: Dysarthric Speech Recognition
- **Input**: Audio recordings from speakers with speech disorders
- **Output**: Transcribed text
- **Focus**: Accessibility and inclusive ASR evaluation

## Key Features

- Specialized dataset for dysarthric speech
- Speakers with cerebral palsy (CP) or ALS
- Intelligibility-based subsets (mild, moderate, severe)
- 3D articulatory feature alignment
- Important for accessibility research

## Evaluation Notes

- The **test** split uses the 5,553 recordings with intelligibility labels.
- Subsets by intelligibility: **mild**, **moderate**, **severe**
- Metrics: **CER** (Character Error Rate), **WER** (Word Error Rate), **SemScore**
- Requires `jiwer` package for CER/WER metrics
- Requires `jellyfish` package for SemScore metric
- Supports batch scoring for efficiency
- Requires an OpenAI-compatible server that supports the `input_audio` content part for audio input.
""",
        eval_split='test',
        subset_list=['mild', 'moderate', 'severe'],
        few_shot_num=0,
        metric_list=['cer', 'wer', 'sem_score'],
        primary_metric='wer',
        aggregation='weighted_mean',
        evaluation_version='v1.3',
        prompt_template='Please recognize the speech and only output the recognized content:',
    )
)
class TorgoAdapter(AudioLanguageAdapter):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.reformat_subset = True
        self.add_overall_metric = False
        self.use_batch_scoring = True

        self.jiwer_cer = None
        self.jiwer_wer = None
        self.normalize_text = None
        self.sem_scorer = None

        if self.has_metric('cer') or self.has_metric('wer'):
            check_import('jiwer', extra='torgo', raise_error=True, feature_name='CER/WER Metric')
            import jiwer

            from evalscope.metrics.utils.text_normalizer.wer import normalize_text

            self.normalize_text = normalize_text
            if self.has_metric('cer'):
                self.jiwer_cer = jiwer.cer
            if self.has_metric('wer'):
                self.jiwer_wer = jiwer.wer

        if self.has_metric('sem_score'):
            check_import('jellyfish', extra='torgo', raise_error=True, feature_name='SemScore Metric')
            try:
                from evalscope.metrics.nlp.metrics import SemScore

                self.sem_scorer = SemScore()
            except Exception as e:
                if self.jiwer_cer is None and self.jiwer_wer is None:
                    raise
                logger.warning(f'[TorgoAdapter] Failed to initialize SemScore: {e}')

    def record_to_sample(self, record) -> Sample:
        content_list = [ContentText(text=self.prompt_template)]
        audio_base64 = bytes_to_base64(record['audio']['bytes'], format='wav', add_header=True, content_type='audio')
        content_list.append(ContentAudio(audio=audio_base64, format='wav'))

        return Sample(
            input=[ChatMessageUser(content=content_list)],
            target=record['transcript'],
            subset_key=record['intelligibility'],
            metadata={
                'transcript': record['transcript'],
                'intelligibility': record['intelligibility'],
                'duration': record['duration'],
            },
        )

    def match_score(
        self, original_prediction: str, filtered_prediction: str, reference: str, task_state: TaskState
    ) -> Score:
        """Compute the selected edit rates and their reference word or character counts."""
        from evalscope.metrics.aggregators import METRIC_WEIGHTS_KEY

        score = Score(extracted_prediction=filtered_prediction, prediction=original_prediction)
        if self.normalize_text is None:
            # SemScore uses the filtered predictions in the batch scoring pass.
            return score

        normalized_prediction = self.normalize_text(filtered_prediction or '', 'en')
        normalized_reference = self.normalize_text(reference, 'en')
        score.extracted_prediction = normalized_prediction

        weights = {}
        if self.jiwer_cer is not None:
            score.value['cer'] = self.jiwer_cer(normalized_reference, normalized_prediction)
            weights['cer'] = len(normalized_reference.strip())
        if self.jiwer_wer is not None:
            score.value['wer'] = self.jiwer_wer(normalized_reference, normalized_prediction)
            weights['wer'] = len(normalized_reference.split())
        score.metadata[METRIC_WEIGHTS_KEY] = weights
        return score

    def aggregate_scores(self, sample_scores: List[SampleScore]) -> List[AggScore]:
        """Retain insertion errors from empty references when pooling corpus CER/WER."""
        from evalscope.metrics.aggregators import METRIC_WEIGHTS_KEY

        aggregates = super().aggregate_scores(sample_scores)
        if self.aggregation != 'weighted_mean':
            return aggregates
        for metric in ('cer', 'wer'):
            scored = [sample for sample in sample_scores if metric in sample.score.value]
            weights = [sample.score.metadata[METRIC_WEIGHTS_KEY][metric] for sample in scored]
            if not scored or all(weights):
                continue
            # jiwer returns insertion counts for empty references rather than a normalized rate.
            edits = sum(sample.score.value[metric] * (weight or 1) for sample, weight in zip(scored, weights))
            total_weight = sum(weights)
            aggregates = [aggregate for aggregate in aggregates if aggregate.metric_name != metric]
            aggregates.append(
                AggScore(
                    metric_name=metric,
                    score=edits / total_weight if total_weight else edits,
                    aggregation=self.aggregation,
                    num=total_weight or len(scored),
                    ids=[sample.sample_id for sample in scored],
                    metadata={'weighted': True, 'samples': len(scored), 'total_weight': total_weight},
                )
            )
        return aggregates

    def batch_match_score(
        self,
        original_predictions: List[str],
        filtered_predictions: List[str],
        references: List[str],
        task_states: List[TaskState],
    ) -> List[Score]:
        """Compute batched ASR metrics (CER, WER, SemScore)."""
        scores: List[Score] = []
        for i in range(len(original_predictions)):
            score = Score(
                extracted_prediction=filtered_predictions[i],
                prediction=original_predictions[i],
                value={},
            )
            scores.append(score)

        # ---- SemScore ----
        if self.has_metric('sem_score') and self.sem_scorer:
            try:
                sem_score = self.sem_scorer.apply(filtered_predictions, references)
                for i in range(len(scores)):
                    scores[i].value.update({'sem_score': sem_score[i]})
            except Exception as e:
                if self.jiwer_cer is None and self.jiwer_wer is None:
                    raise
                logger.warning(f'[TorgoAdapter] SemScore batch calculation failed: {e}')

        return scores
