from typing import Any, Dict, List

from evalscope.api.benchmark import BenchmarkMeta, MultiChoiceAdapter
from evalscope.api.benchmark.adapters.vision_language_adapter import ImageChoiceAdapter
from evalscope.api.dataset import Sample
from evalscope.api.messages import ChatMessageUser, Content, ContentImage, ContentText
from evalscope.api.registry import register_benchmark
from evalscope.constants import Tags
from evalscope.utils.logger import get_logger
from evalscope.utils.multi_choices import MultipleChoiceTemplate, answer_character, prompt

logger = get_logger()

MULT_CHOICE_PROMPT = MultipleChoiceTemplate.SINGLE_ANSWER_COT


@register_benchmark(
    BenchmarkMeta(
        name='micro_vqa',
        pretty_name='MicroVQA',
        dataset_id='evalscope/MicroVQA',
        hf_dataset_id='jmhb/microvqa',
        tags=[Tags.KNOWLEDGE, Tags.MULTIPLE_CHOICE, Tags.MULTI_MODAL, Tags.MEDICAL],
        description="""
## Overview

MicroVQA is an expert-curated benchmark for multimodal reasoning in microscopy-based scientific research. It evaluates AI models' ability to understand and reason about microscopy images across various scientific domains.

## Task Description

- **Task Type**: Scientific Microscopy Visual Question Answering
- **Input**: Microscopy image(s) + scientific question with choices
- **Output**: Correct answer choice
- **Domain**: Microscopy, scientific research, medical imaging

## Key Features

- Expert-curated microscopy questions
- Multiple microscopy image types
- Tests scientific visual reasoning
- Medical and biological imaging focus
- Multiple-choice format with CoT prompting

## Evaluation Notes

- Default configuration uses **0-shot** evaluation
- Evaluates on test split
- Simple accuracy metric
- Uses Chain-of-Thought (CoT) prompting
""",
        metric_list=['acc'],
        eval_split='test',
        prompt_template=MULT_CHOICE_PROMPT,
        evaluation_version='v1.2',
    )
)
class MicroVQAAdapter(ImageChoiceAdapter, MultiChoiceAdapter):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if not isinstance(self.shuffle_choices, bool):
            raise ValueError('MicroVQA shuffle_choices must be a boolean. Set the top-level seed to control shuffling.')

    def record_to_sample(self, record: Dict[str, Any]) -> Sample:
        question: str = record.get('question', '')

        answers_list: List[str] = record['choices']
        content_list: List[Content] = []
        input_text = prompt(question=question, choices=answers_list, template=self.prompt_template)
        content_list.append(ContentText(text=input_text))

        for image in record.get('images_list') or []:
            image_base64 = self._image_bytes_to_base64(image['bytes'], default_format='png', guess_mimetype=True)
            content_list.append(ContentImage(image=image_base64))

        target = answer_character(record['correct_index'])

        metadata: Dict[str, Any] = {
            'question': question,
            'key_question': record.get('key_question'),
            'key_image': record.get('key_image'),
            'correct_answer': record.get('correct_answer'),
            'question_0': record.get('question_0'),
            'answer_0': record.get('answer_0'),
            'comments_0': record.get('comments_0'),
            'incorrect_answer_0': record.get('incorrect_answer_0'),
            'question_1': record.get('question_1'),
            'choices_1': record.get('choices_1'),
            'correct_index_1': record.get('correct_index_1'),
            'question_2': record.get('question_2'),
            'choices_2': record.get('choices_2'),
            'correct_index_2': record.get('correct_index_2'),
            'question_3': record.get('question_3'),
            'choices_3': record.get('choices_3'),
            'correct_index_3': record.get('correct_index_3'),
            'task': record.get('task'),
            'task_str': record.get('task_str'),
            'context_image_generation': record.get('context_image_generation'),
            'context_motivation': record.get('context_motivation'),
            'images_source': record.get('images_source'),
            'image_caption': record.get('image_caption'),
            'key_person': record.get('key_person'),
        }

        return Sample(
            input=[ChatMessageUser(content=content_list)],
            choices=answers_list,
            target=target,
            metadata=metadata,
        )
