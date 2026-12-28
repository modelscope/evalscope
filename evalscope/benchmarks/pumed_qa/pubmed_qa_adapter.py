import re
from typing import Any, Dict, List, Optional

from evalscope.api.benchmark import BenchmarkMeta, DefaultDataAdapter
from evalscope.api.dataset import Sample
from evalscope.api.messages import ChatMessageUser, Content, ContentText
from evalscope.api.metric.scorer import AggScore, SampleScore, Score
from evalscope.api.registry import register_benchmark
from evalscope.constants import Tags
from evalscope.utils.logger import get_logger

logger = get_logger()

# As in evalscope.utils.yes_no: labels count as whole words written as the prompt asks ("YES") or capitalized
# ("Yes"), so lowercase prose such as "there is no evidence" is not read as a label; a bare lowercase label is.
_VERDICT_PATTERN = re.compile(r'\b(YES|Yes|NO|No|MAYBE|Maybe)\b')
_LOWERCASE_EXACT_PATTERN = re.compile(r'(yes|no|maybe)[.!]?')


def extract_verdict(prediction: str) -> Optional[str]:
    """Return 'YES', 'NO' or 'MAYBE' when the reply gives exactly one of them, otherwise None."""
    exact = _LOWERCASE_EXACT_PATTERN.fullmatch(prediction.strip())
    if exact:
        return exact.group(1).upper()
    verdicts = {verdict.upper() for verdict in _VERDICT_PATTERN.findall(prediction)}
    return verdicts.pop() if len(verdicts) == 1 else None


DESCRIPTION = """
## Overview

PubMedQA is a biomedical question answering dataset designed to evaluate models' ability to reason over biomedical research texts. It contains questions derived from PubMed abstracts with yes/no/maybe answers.

## Task Description

- **Task Type**: Biomedical Question Answering (Yes/No/Maybe)
- **Input**: PubMed abstract with a research question
- **Output**: Answer (YES, NO, or MAYBE)
- **Domain**: Biomedical research, scientific literature

## Key Features

- Questions from real PubMed research abstracts
- Three-way classification (YES/NO/MAYBE)
- Tests scientific reasoning and comprehension
- Expert-annotated with reasoning explanations
- Useful for biomedical AI evaluation

## Evaluation Notes

- Default configuration uses **0-shot** evaluation
- Metrics: Accuracy, Precision, Recall, F1-Score, Yes Ratio, Maybe Ratio
- Aggregation method: F1-score (macro average)
- Answers should be YES, NO, or MAYBE without explanation
"""


@register_benchmark(
    BenchmarkMeta(
        name='pubmedqa',
        evaluation_version='v1.3',
        pretty_name='PubMedQA',
        tags=[Tags.KNOWLEDGE, Tags.YES_NO],
        description=DESCRIPTION.strip(),
        dataset_id='extraordinarylab/pubmed-qa',
        hf_dataset_id='extraordinarylab/pubmed-qa',
        metric_list=['accuracy', 'precision', 'recall', 'f1_score', 'yes_ratio', 'maybe_ratio'],
        primary_metric='accuracy',
        aggregation='f1',
        few_shot_num=0,
        eval_split='test',
        prompt_template='{question}\nPlease answer YES or NO or MAYBE without an explanation.',
    )
)
class PubMedQAAdapter(DefaultDataAdapter):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.add_overall_metric = False

    def record_to_sample(self, record: Dict[str, Any]) -> Sample:
        abstract = record['context']
        question = record['question']
        question = f'Abstract: {abstract}\n\nQuestion: {question}'
        input_text = self.prompt_template.format(question=question)
        content_list: List[Content] = [ContentText(text=input_text)]
        answer = str(record['answer']).upper()  # 'YES' or 'NO' or 'MAYBE'
        return Sample(
            input=[ChatMessageUser(content=content_list)],
            target=answer,
            metadata={
                'answer': record['answer'],
                'reasoning': record['reasoning'],
            },
        )

    def match_score(self, original_prediction, filtered_prediction, reference, task_state) -> Score:
        score = Score(
            extracted_prediction=filtered_prediction,
            prediction=original_prediction,
        )
        # Credit only a reply giving exactly one label; one naming several is not credited for each of them
        score.value = {'acc': 1 if extract_verdict(filtered_prediction) == reference else 0}
        return score

    def aggregate_scores(self, sample_scores: List[SampleScore]) -> List[AggScore]:
        """
        Custom aggregation to compute accuracy, precision, recall, f1_score, yes_ratio and maybe_ratio.
        Handles multi-class classification with YES, NO, and MAYBE answers.
        """

        def compute_metrics(scores: List[SampleScore]):
            # Initialize confusion matrix for multi-class classification
            confusion_matrix = {
                'YES': {'YES': 0, 'NO': 0, 'MAYBE': 0},
                'NO': {'YES': 0, 'NO': 0, 'MAYBE': 0},
                'MAYBE': {'YES': 0, 'NO': 0, 'MAYBE': 0},
            }

            yes_count = 0
            maybe_count = 0
            total_count = len(scores)
            correct_count = 0
            actual_counts = dict.fromkeys(confusion_matrix, 0)

            for ss in scores:
                gt = ss.sample_metadata['answer'].strip().upper()
                if gt in actual_counts:
                    actual_counts[gt] += 1

                correct_count += ss.score.main_value
                pred = extract_verdict(ss.score.extracted_prediction or '')

                if pred:
                    if pred == 'YES':
                        yes_count += 1
                    elif pred == 'MAYBE':
                        maybe_count += 1

                    if gt in confusion_matrix and pred in confusion_matrix[gt]:
                        confusion_matrix[gt][pred] += 1

            # Calculate accuracy
            accuracy = correct_count / total_count if total_count > 0 else 0.0

            # Calculate per-class precision, recall, and F1
            classes = ['YES', 'NO', 'MAYBE']
            precision_values = []
            recall_values = []
            f1_values = []

            for cls in classes:
                # True positives for this class
                tp = confusion_matrix[cls][cls]

                # Calculate predicted positives (column sum)
                pred_pos = sum(confusion_matrix[true_cls][cls] for true_cls in classes)

                # Unrecognized answers are false negatives, even without a predicted class.
                act_pos = actual_counts[cls]

                # Calculate precision and recall for this class
                cls_precision = tp / pred_pos if pred_pos > 0 else 0.0
                cls_recall = tp / act_pos if act_pos > 0 else 0.0

                # Calculate F1 for this class
                cls_f1 = (
                    (2 * cls_precision * cls_recall) / (cls_precision + cls_recall)
                    if (cls_precision + cls_recall) > 0
                    else 0.0
                )

                precision_values.append(cls_precision)
                recall_values.append(cls_recall)
                f1_values.append(cls_f1)

            # Macro average (simple average across all classes)
            precision = sum(precision_values) / len(precision_values) if precision_values else 0.0
            recall = sum(recall_values) / len(recall_values) if recall_values else 0.0
            f1_score = sum(f1_values) / len(f1_values) if f1_values else 0.0

            # Calculate ratios
            yes_ratio = yes_count / total_count if total_count > 0 else 0.0
            maybe_ratio = maybe_count / total_count if total_count > 0 else 0.0

            return {
                'accuracy': accuracy,
                'precision': precision,
                'recall': recall,
                'f1_score': f1_score,
                'yes_ratio': yes_ratio,
                'maybe_ratio': maybe_ratio,
            }

        usable_scores = [ss for ss in sample_scores if ss.score.status.is_usable and ss.score.value]
        if sample_scores and not usable_scores:
            return []

        overall_metrics = compute_metrics(usable_scores)
        agg_scores = []
        for metric_name, value in overall_metrics.items():
            agg_scores.append(AggScore(metric_name=metric_name, score=value, num=len(usable_scores), metadata={}))

        return agg_scores
