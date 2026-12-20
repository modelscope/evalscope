from typing import Any, Dict, List

from evalscope.api.benchmark import BenchmarkMeta, MultiChoiceAdapter, VisionLanguageAdapter
from evalscope.api.dataset import Sample
from evalscope.api.messages import ChatMessageUser, Content, ContentText
from evalscope.api.registry import register_benchmark
from evalscope.constants import Tags
from evalscope.utils.multi_choices import format_letter_choices

MULT_CHOICE_PROMPT = r"""
Answer the following multiple choice question. The last line of your response should be of the following format:
'ANSWER: [LETTER]' (without quotes) where [LETTER] is one of {letters}.

{question}
""".strip()

SUBSET_LIST = [
    'Art_Style',
    'Counting',
    'Forensic_Detection',
    'Functional_Correspondence',
    'IQ_Test',
    'Jigsaw',
    'Multi-view_Reasoning',
    'Object_Localization',
    'Relative_Depth',
    'Relative_Reflectance',
    'Semantic_Correspondence',
    'Spatial_Relation',
    'Visual_Correspondence',
    'Visual_Similarity',
]


@register_benchmark(
    BenchmarkMeta(
        name='blink',
        pretty_name='BLINK',
        tags=[Tags.MULTI_MODAL, Tags.KNOWLEDGE, Tags.MULTIPLE_CHOICE],
        description="""
## Overview

BLINK is a benchmark designed to evaluate the core visual perception abilities of Multimodal Large Language Models (MLLMs). It transforms 14 classic computer vision tasks into 3,807 multiple-choice questions with single or multiple images and visual prompts.

## Task Description

- **Task Type**: Visual Perception Multiple-Choice QA
- **Input**: One or more images + multiple-choice question
- **Output**: Single answer letter
- **Domains**: Visual perception, correspondence, reasoning, detection

## Key Features

- Covers 14 diverse visual perception tasks
- Supports single and multi-image inputs (up to 4 images)
- Tests fundamental visual understanding capabilities
- Categories include: Art Style, Counting, Forensic Detection, IQ Test, Jigsaw, Multi-view Reasoning, Object Localization, and more
- Questions derived from classic computer vision benchmarks

## Evaluation Notes

- Default evaluation uses the **val** split
- Primary metric: **Accuracy** on multiple-choice questions
- Uses "ANSWER: [LETTER]" format for responses
- Results can be analyzed across 14 different perception categories
""",  # noqa: E501
        dataset_id='evalscope/BLINK',
        hf_dataset_id='BLINK-Benchmark/BLINK',
        subset_list=SUBSET_LIST,
        metric_list=['acc'],
        eval_split='val',
        prompt_template=MULT_CHOICE_PROMPT,
        evaluation_version='v1.1',
    )
)
class BLINKAdapter(VisionLanguageAdapter, MultiChoiceAdapter):
    MAX_IMAGES: int = 4

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        if not isinstance(self.shuffle_choices, bool):
            raise ValueError(
                f'{self.name} shuffle_choices must be a boolean. Use the top-level seed for reproducible shuffling.'
            )
        if self.shuffle_choices:
            raise ValueError(
                f'Set shuffle_choices=False for {self.name} because its answer options are fixed in the question text.'
            )

    def record_to_sample(self, record: Dict[str, Any]) -> Sample:
        choices = record.get('choices')
        input_text = MULT_CHOICE_PROMPT.format(question=record['prompt'], letters=format_letter_choices(choices))
        content_list: List[Content] = [ContentText(text=input_text)]

        for image in self._extract_media(record, 'image').values():
            content_list.append(self._content_image_from_value(image))

        label_answer = record['answer'].strip('(').strip(')')
        return Sample(input=[ChatMessageUser(content=content_list)], choices=choices, target=label_answer)
