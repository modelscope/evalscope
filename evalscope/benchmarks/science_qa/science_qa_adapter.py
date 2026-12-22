from functools import partial
from typing import Any, Dict, List

from evalscope.api.benchmark import BenchmarkMeta, MultiChoiceAdapter
from evalscope.api.benchmark.adapters.vision_language_adapter import ImageChoiceAdapter
from evalscope.api.dataset import DataLoader, Dataset, Sample
from evalscope.api.evaluator import TaskState
from evalscope.api.messages import ChatMessageUser, Content, ContentImage, ContentText
from evalscope.api.registry import register_benchmark
from evalscope.constants import HubType, Tags
from evalscope.utils.io_utils import bytes_to_base64
from evalscope.utils.logger import get_logger
from evalscope.utils.multi_choices import MultipleChoiceTemplate, answer_character, parse_answers, prompt

logger = get_logger()

MODELSCOPE_DATASET_ID = 'evalscope/ScienceQA'
MULT_CHOICE_PROMPT = MultipleChoiceTemplate.SINGLE_ANSWER_COT


@register_benchmark(
    BenchmarkMeta(
        name='science_qa',
        pretty_name='ScienceQA',
        dataset_id=MODELSCOPE_DATASET_ID,
        hf_dataset_id='derek-thomas/ScienceQA',
        tags=[Tags.KNOWLEDGE, Tags.MULTIPLE_CHOICE, Tags.MULTI_MODAL],
        description="""
## Overview

ScienceQA is a multimodal benchmark consisting of multiple-choice science questions derived from elementary and high school curricula. It covers diverse subjects including natural science, social science, and language science, with optional text and image contexts.

## Task Description

- **Task Type**: Multimodal Science Question Answering
- **Input**: Question and multiple choices, with optional text (`hint`) and image contexts
- **Output**: Correct answer choice letter
- **Domain**: Natural science, social science, language science

## Key Features

- Questions sourced from real K-12 science curricula
- Text and image contexts are optional and vary by question
- Annotated with detailed background knowledge and solution explanations
- Supports research into chain-of-thought reasoning
- Covers multiple grade levels and difficulty ranges
- Rich metadata including topic, skill, and category information

## Evaluation Notes

- Default evaluation uses the **test** split
- Primary metric: **Accuracy** on multiple-choice questions
- Uses Chain-of-Thought (CoT) prompting for reasoning
- Evaluation version **v1.1** prepends non-empty `hint` text as `Context: ...` before the question; empty hints add no context
- The `lecture` and `solution` annotations are retained as metadata and excluded from evaluation prompts
- Questions span grades from elementary to high school
""",  # noqa: E501
        metric_list=['acc'],
        eval_split='test',
        prompt_template=MULT_CHOICE_PROMPT,
        evaluation_version='v1.2',
    )
)
class ScienceQAAdapter(ImageChoiceAdapter, MultiChoiceAdapter):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def load_subset(self, subset: str, data_loader: type[DataLoader]) -> Dataset:
        """Select the requested Parquet split on the built-in ModelScope mirror."""
        if self.dataset_hub == HubType.MODELSCOPE and self.dataset_id == MODELSCOPE_DATASET_ID:
            # Without explicit file patterns the SDK discovers all splits but verifies only the requested one.
            data_loader = partial(data_loader, data_files={self.eval_split: f'data/{self.eval_split}-*.parquet'})
        return super().load_subset(subset, data_loader)

    def record_to_sample(self, record: Dict[str, Any]) -> Sample:
        question: str = record.get('question', '')
        # `hint` is the official ScienceQA context; questions such as "Which text structure does the text use?"
        # cannot be answered without it.
        hint = (record.get('hint') or '').strip()
        if hint:
            question = f'Context: {hint}\n{question}'

        answers_list: List[str] = record['choices']
        content_list: List[Content] = []
        input_text = prompt(question=question, choices=answers_list, template=self.prompt_template)
        content_list.append(ContentText(text=input_text))

        image = record.get('image')
        if image:
            image_base64 = bytes_to_base64(image['bytes'], format='png', add_header=True)
            content_list.append(ContentImage(image=image_base64))

        target = answer_character(record['answer'])

        metadata: Dict[str, Any] = {
            'question': question,
            'hint': record.get('hint'),
            'task': record.get('task'),
            'grade': record.get('grade'),
            'subject': record.get('subject'),
            'topic': record.get('topic'),
            'category': record.get('category'),
            'skill': record.get('skill'),
            'lecture': record.get('lecture'),
            'solution': record.get('solution'),
        }

        return Sample(
            input=[ChatMessageUser(content=content_list)],
            choices=answers_list,
            target=target,
            metadata=metadata,
        )
