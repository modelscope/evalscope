# flake8: noqa: E501
import re
from decimal import Decimal
from typing import Any, Dict, List, Optional

from evalscope.api.benchmark import BenchmarkMeta, VisionLanguageAdapter
from evalscope.api.dataset import Sample
from evalscope.api.evaluator import TaskState
from evalscope.api.messages import ChatMessageUser, Content, ContentImage, ContentText
from evalscope.api.metric.scorer import Score
from evalscope.api.registry import register_benchmark
from evalscope.constants import Tags

DESCRIPTION = """
## Overview

CountQA probes object counting, a basic perceptual skill that multimodal models are largely
unevaluated on. Its images were hand-captured in everyday environments and deliberately feature
high object density, clutter and occlusion, so counting cannot be solved by detecting a handful of
well-separated objects.

## Task Description

- **Task Type**: Free-form Visual Question Answering (object counting)
- **Input**: A real-world photograph + a counting question (e.g. "How many jackets are there?")
- **Output**: A single integer
- **Domain**: Everyday scenes — groceries, kitchenware, tools, clothing, office and outdoor objects

## Key Features

- 1,528 question-answer pairs over 1,001 images; an image may carry several questions
- Ground-truth counts were annotated *in situ* during capture rather than post-hoc, and range from 0 to 400
- Questions include compositional ones that require summing over several object types
- Roughly half the images are cluttered rather than focused on a single subject (recorded as
  ``is_focused`` in each sample's metadata), and scene categories are recorded as ``categories``

## Evaluation Notes

- Default evaluation uses the **test** split as a single subset
- Primary metric: **Accuracy** (`accuracy`) — Exact Match against the ground-truth integer
- Secondary metric: **relaxed_acc** — the paper's Relaxed Accuracy, counting a prediction correct
  when it is within 5% of the ground truth
- The paper's system prompt is used as-is; it constrains the reply to a bare integer
- EvalScope deterministically examines the first numeric value in the reply. It accepts nonnegative
  whole counts, including forms such as `7.00` and `1,234`. Missing values, negative values,
  non-integral decimals, fractions, exponent notation, and malformed comma grouping score 0 on both
  metrics. Later numbers are ignored. The paper uses a rewriter LLM to extract the first numeric
  value from verbose replies.
- Scoring is deterministic arithmetic and needs no LLM judge: keep `judge.strategy` at `rule` or
  `auto`, since `llm` replaces both metrics with a generic judge score. To read a different number
  out of a model that ignores the output format, prepend a per-run filter such as
  `filters={'regex': {'regex_pattern': '(\\d+)', 'group_select': -1}}` (last number) via
  `dataset_args` rather than editing the adapter
- [Paper](https://arxiv.org/abs/2508.06585)
"""

# Verbatim system prompt from Appendix C of the paper.
SYSTEM_PROMPT = (
    'You are a helpful assistant that counts the number of items in an image. The user will provide an image '
    'and ask a question about the number of a certain type of item in the image. If the user question is '
    'referring to multiple objects, it means that you need to provide a sum of the number of items. You will '
    'count the number of items and return the number as an integer. Your output should STRICTLY be a single '
    'integer and nothing else.'
)

# Tolerance of the paper's Relaxed Accuracy metric.
RELAXED_TOLERANCE = 0.05

_NUMBER_PUNCTUATION = str.maketrans('−－＋．，／⁄', '--+.,//')
_NUMBER_PATTERN = re.compile(
    r'[+-]?(?:(?P<integer>\d+(?:,\d+)*)(?:\.\d*)?|\.\d+)'
    r'(?P<unsupported_suffix>[eE][+-]?\d+|[ \t]*/[ \t]*[+-]?\d+)?'
)
_GROUPED_INTEGER_PATTERN = re.compile(r'\d{1,3}(?:,\d{3})+')


def parse_count(prediction: str) -> Optional[int]:
    """Parse the predicted count from a model reply.

    Accept a first integer or fixed-point value that represents a nonnegative whole count.
    A missing or invalid first value yields no count, even if a later integer is present.
    """
    match = _NUMBER_PATTERN.search(prediction.translate(_NUMBER_PUNCTUATION))
    if match is None or match.group('unsupported_suffix'):
        return None
    integer = match.group('integer')
    if integer and ',' in integer and not _GROUPED_INTEGER_PATTERN.fullmatch(integer):
        return None
    value = Decimal(match.group().replace(',', ''))
    if value < 0 or value != value.to_integral_value():
        return None
    return int(value)


@register_benchmark(
    BenchmarkMeta(
        name='count_qa',
        evaluation_version='v1.1',
        pretty_name='CountQA',
        dataset_id='evalscope/CountQA',
        hf_dataset_id='Jayant-Sravan/CountQA',
        tags=[Tags.MULTI_MODAL, Tags.QA, Tags.REASONING],
        description=DESCRIPTION,
        paper_url='https://arxiv.org/abs/2508.06585',
        metric_list=['acc', 'relaxed_acc'],
        primary_metric='accuracy',
        eval_split='test',
        system_prompt=SYSTEM_PROMPT,
    )
)
class CountQAAdapter(VisionLanguageAdapter):
    """Data adapter for evalscope/CountQA.

    Each record is one image holding aligned ``questions`` / ``answers`` lists, so
    ``record_to_sample`` returns one sample per question, all sharing the encoded image.
    Scoring is deterministic: the predicted integer is compared with the ground-truth count
    exactly (Exact Match) and within the paper's 5% tolerance (Relaxed Accuracy).
    """

    def record_to_sample(self, record: Dict[str, Any]) -> List[Sample]:
        """Expand one image record into one sample per counting question."""
        # Both the remote loader and the local parquet loader set decode=False on Image columns,
        # so the field always arrives as a {'bytes': ..., 'path': ...} dict.  The dataset mixes
        # JPEG and PNG images, hence the sniffed MIME type rather than a fixed one.
        image_base64 = self._image_bytes_to_base64(record['image']['bytes'], guess_mimetype=True)

        samples: List[Sample] = []
        for question, answer in zip(record['questions'], record['answers']):
            content_list: List[Content] = [
                ContentImage(image=image_base64),
                ContentText(text=question),
            ]
            samples.append(
                Sample(
                    input=[ChatMessageUser(content=content_list)],
                    target=str(answer).strip(),
                    metadata={
                        'is_focused': record.get('is_focused'),
                        'categories': record.get('categories'),
                    },
                )
            )
        return samples

    def extract_answer(self, prediction: str, task_state: TaskState) -> str:
        """Return the predicted count as a string, or an empty string if the reply has none."""
        count = parse_count(prediction)
        return '' if count is None else str(count)

    def match_score(
        self,
        original_prediction: str,
        filtered_prediction: str,
        reference: str,
        task_state: TaskState,
    ) -> Score:
        """Score the predicted count with Exact Match and Relaxed Accuracy."""
        score = Score(extracted_prediction=filtered_prediction, prediction=original_prediction)

        reference_count = int(reference)
        if filtered_prediction:
            predicted_count = int(filtered_prediction)
            exact = float(predicted_count == reference_count)
            # A ground truth of 0 has no meaningful relative tolerance, so it stays exact.
            relaxed = (
                exact
                if reference_count == 0
                else float(abs(predicted_count - reference_count) <= RELAXED_TOLERANCE * reference_count)
            )
        else:
            exact = relaxed = 0.0

        score.value = {'acc': exact, 'relaxed_acc': relaxed}
        score.main_score_name = 'acc'
        return score
