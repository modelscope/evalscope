import json
import math
from numbers import Real
from typing import Any, Dict, List

from evalscope.api.benchmark import BenchmarkMeta, VisionLanguageAdapter
from evalscope.api.dataset import Sample
from evalscope.api.evaluator import TaskState
from evalscope.api.messages import ChatMessageUser, Content, ContentImage, ContentText
from evalscope.api.metric import Score
from evalscope.api.registry import register_benchmark
from evalscope.constants import Tags
from evalscope.utils.logger import get_logger
from evalscope.utils.multi_choices import extract_answer_line

from .answer_normalization import normalize_annotated_answer, normalize_exact_answer

logger = get_logger()

PROMPT_TEMPLATE = """Answer the question according to the image using a short phrase.
{question}
The last line of your response should be of the form "ANSWER: [ANSWER]" (without quotes)."""


def _vqa_soft_accuracy(prediction: str, answers: List[str]) -> float:
    """VQA accuracy averaged over leave-one-out annotator sets, with a legacy single-reference fallback.

    This is the official VQA evaluation (vqaEval.py), where 3 matches out of 10 answers score 0.9, not 1.0.
    """
    if not prediction.strip() or not answers:
        return 0.0
    if len(answers) == 1:
        norm_pred = normalize_exact_answer(prediction)
        return float(bool(norm_pred) and norm_pred == normalize_exact_answer(answers[0])) / 3.0

    prediction = prediction.replace('\n', ' ').replace('\t', ' ').strip()
    answers = [answer.replace('\n', ' ').replace('\t', ' ').strip() for answer in answers]
    # The toolkit only applies punctuation, number and contraction rules when annotators disagree.
    if len(set(answers)) > 1:
        prediction = normalize_annotated_answer(prediction)
        answers = [normalize_annotated_answer(answer) for answer in answers]
    hits = [answer == prediction for answer in answers]
    matches = sum(hits)
    return sum(min(1.0, (matches - hit) / 3.0) for hit in hits) / len(hits)


def _vqa_exact_match(prediction: str, answers: List[str]) -> float:
    norm_pred = normalize_exact_answer(prediction)
    return float(norm_pred in {normalize_exact_answer(a) for a in answers})


def _answer_text(value: Any) -> str:
    if isinstance(value, str):
        return value if value.strip() else ''
    if isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(value):
        return str(value)
    return ''


def _ensure_answer_list(value: Any) -> List[str]:
    results = []
    items = value if isinstance(value, list) else [value]
    for item in items:
        if isinstance(item, dict):
            # Convert numeric zero before testing for a missing annotation.
            answer = _answer_text(item.get('answer')) or _answer_text(item.get('text'))
        else:
            answer = _answer_text(item)
        if answer:
            results.append(answer)
    return results


@register_benchmark(
    BenchmarkMeta(
        name='vqav2',
        pretty_name='VQAv2',
        description="""
## Overview

VQAv2 is the balanced Visual Question Answering benchmark built on COCO images. It evaluates whether
multimodal models can answer open-ended natural-language questions grounded in image content.

## Task Description

- **Task Type**: Open-ended visual question answering
- **Input**: Image + natural-language question
- **Output**: Short answer phrase
- **Domains**: General image understanding, object recognition, counting, attributes, relations

## Evaluation Notes

- Default data source: `lmms-lab/VQAv2` on ModelScope, `validation` split
- Primary metric: **VQAv2 soft accuracy** over human annotator answers
- Also reports normalized exact match against the available answer set
- The adapter accepts common answer formats: list of strings, list of answer dicts, or `multiple_choice_answer`
""",
        tags=[Tags.MULTI_MODAL, Tags.QA],
        dataset_id='lmms-lab/VQAv2',
        hf_dataset_id='lmms-lab/VQAv2',
        paper_url='https://arxiv.org/abs/1612.00837',
        subset_list=['default'],
        metric_list=['vqa_score', 'exact_match'],
        primary_metric='vqa_score',
        eval_split='validation',
        prompt_template=PROMPT_TEMPLATE,
        evaluation_version='v1.4',
    )
)
class VQAv2Adapter(VisionLanguageAdapter):
    """Adapter for VQAv2 open-ended visual question answering."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)

    def record_to_sample(self, record: Dict[str, Any]) -> Sample:
        question = str(record.get('question') or '').strip()
        answers = _ensure_answer_list(record.get('answers'))
        if not answers:
            answers = _ensure_answer_list(record.get('multiple_choice_answer'))
        if not answers:
            answers = _ensure_answer_list(record.get('answer'))

        content_list: List[Content] = [ContentText(text=self.prompt_template.format(question=question))]
        image = record.get('image')
        if image:
            if isinstance(image, dict) and image.get('bytes'):
                image_b64 = self._image_bytes_to_base64(image['bytes'], default_format='jpeg')
            elif isinstance(image, bytes):
                image_b64 = self._image_bytes_to_base64(image, default_format='jpeg')
            else:
                image_b64 = str(image)
            content_list.append(ContentImage(image=image_b64))

        return Sample(
            input=[ChatMessageUser(content=content_list)],
            target=json.dumps(answers, ensure_ascii=False),
            metadata={
                'question': question,
                'answers': answers,
                'multiple_choice_answer': record.get('multiple_choice_answer'),
                'question_id': record.get('question_id'),
                'question_type': record.get('question_type'),
                'answer_type': record.get('answer_type'),
            },
        )

    def extract_answer(self, prediction: str, task_state: TaskState) -> str:
        answer = extract_answer_line(prediction)
        if answer is not None:
            return answer.strip('"\'')
        return (prediction or '').strip().strip('"\'')

    def match_score(
        self, original_prediction: str, filtered_prediction: str, reference: str, task_state: TaskState
    ) -> Score:
        answers = task_state.metadata.get('answers') or []
        score = Score(extracted_prediction=filtered_prediction, prediction=original_prediction)
        score.value = {
            'vqa_score': _vqa_soft_accuracy(filtered_prediction, answers),
            'exact_match': _vqa_exact_match(filtered_prediction, answers),
        }
        score.main_score_name = 'vqa_score'
        return score
