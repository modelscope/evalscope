import re
from typing import Any, Dict, List

from evalscope.api.benchmark import BenchmarkMeta, MultiChoiceAdapter, VisionLanguageAdapter
from evalscope.api.dataset import Sample
from evalscope.api.evaluator import TaskState
from evalscope.api.messages import ChatMessageUser, Content, ContentImage, ContentText
from evalscope.api.registry import register_benchmark
from evalscope.constants import Tags
from evalscope.utils.io_utils import bytes_to_base64
from evalscope.utils.logger import get_logger
from evalscope.utils.multi_choices import prompt_with_inline_choices

logger = get_logger()

MULT_CHOICE_PROMPT = r"""
Answer the following multiple choice question.
The last line of your response should be of the following format:
'ANSWER: [LETTER]' (without quotes)
where [LETTER] is one of A,B,C,D. Think step by step before answering.

{question}
""".strip()

SUBSET_LIST = [
    'coarse perception',
    'fine-grained perception',
    'instance reasoning',
    'logical reasoning',
    'math',
    'science & technology',
]


@register_benchmark(
    BenchmarkMeta(
        name='mm_star',
        pretty_name='MMStar',
        tags=[Tags.MULTI_MODAL, Tags.KNOWLEDGE, Tags.MULTIPLE_CHOICE],
        description="""
## Overview

MMStar is an elite vision-indispensable multimodal benchmark designed to ensure genuine visual dependency in evaluation. Each sample is carefully curated to require actual visual understanding, minimizing data leakage and testing advanced multimodal capabilities.

## Task Description

- **Task Type**: Vision-Dependent Multiple-Choice QA
- **Input**: Image + multiple-choice question requiring visual understanding
- **Output**: Single answer letter (A/B/C/D)
- **Domains**: Perception, reasoning, math, science & technology

## Key Features

- Ensures visual dependency - questions cannot be answered without images
- Minimal data leakage from training corpora
- Tests advanced multimodal reasoning capabilities
- Six categories: coarse perception, fine-grained perception, instance reasoning, logical reasoning, math, science & technology
- High-quality curated samples with verified visual necessity

## Evaluation Notes

- Default evaluation uses the **val** split
- Primary metric: **Accuracy** on multiple-choice questions
- Uses Chain-of-Thought (CoT) prompting with "ANSWER: [LETTER]" format
- Results reported per category and overall
""",  # noqa: E501
        dataset_id='evalscope/MMStar',
        hf_dataset_id='Lin-Chen/MMStar',
        subset_list=SUBSET_LIST,
        metric_list=['acc'],
        default_subset='val',
        eval_split='val',
        prompt_template=MULT_CHOICE_PROMPT,
        evaluation_version='v1.1',
    )
)
class MMStarAdapter(VisionLanguageAdapter, MultiChoiceAdapter):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)

        self.reformat_subset = True

    def record_to_sample(self, record: Dict[str, Any]) -> Sample:
        template = self.prompt_template if self.prompt_template is not None else MULT_CHOICE_PROMPT
        choices = ['A', 'B', 'C', 'D']
        input_text = prompt_with_inline_choices(question=record['question'], choices=choices, template=template)
        content_list: List[Content] = [ContentText(text=input_text)]
        image = record.get('image')
        if image:
            image_base64 = bytes_to_base64(image['bytes'], format='jpeg', add_header=True)
            content_list.append(ContentImage(image=image_base64))
        label_answer = record.get('answer')
        return Sample(
            input=[ChatMessageUser(content=content_list)],
            choices=choices,
            target=label_answer,
            subset_key=record.get('category'),
            metadata={
                'index': record.get('index'),
                'category': record.get('category'),
                'l2_category': record.get('l2_category'),
                'source': record.get('meta_info', {}).get('source'),
                'split': record.get('meta_info', {}).get('split'),
                'image_path': record.get('meta_info', {}).get('image_path'),
            },
        )
