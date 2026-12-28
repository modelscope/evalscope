# flake8: noqa: E501
import re
from typing import Any, Dict

from evalscope.api.benchmark import BenchmarkMeta
from evalscope.api.benchmark.adapters.vision_language_adapter import ImageChoiceAdapter
from evalscope.api.dataset import Sample
from evalscope.api.evaluator import TaskState
from evalscope.api.messages import ChatMessageUser, Content, ContentImage, ContentText
from evalscope.api.metric import Score
from evalscope.api.registry import register_benchmark
from evalscope.constants import Tags
from evalscope.utils.io_utils import bytes_to_base64
from evalscope.utils.logger import get_logger
from evalscope.utils.multi_choices import (
    MULTI_CHOICE_ANSWER_PARSER_VERSION,
    MultipleChoiceTemplate,
    parse_answers,
    prompt,
)

logger = get_logger()

OPEN_PROMPT = '{question}\nPlease reason step by step, and put your final answer within \\boxed{{}} without units.'

MULT_CHOICE_PROMPT = MultipleChoiceTemplate.SINGLE_ANSWER_COT

MULTI_CHOICE_TYPE = 'multi_choice'
OPEN_TYPE = 'free_form'


@register_benchmark(
    BenchmarkMeta(
        evaluation_version='v1.5',
        name='math_vista',
        pretty_name='MathVista',
        dataset_id='evalscope/MathVista',
        hf_dataset_id='AI4Math/MathVista',
        tags=[Tags.MATH, Tags.REASONING, Tags.MULTIPLE_CHOICE, Tags.MULTI_MODAL],
        description="""
## Overview

MathVista is a comprehensive benchmark for mathematical reasoning in visual contexts. It combines newly created datasets with existing benchmarks to evaluate models on diverse visual mathematical reasoning tasks across multiple domains.

## Task Description

- **Task Type**: Visual Mathematical Reasoning
- **Input**: Image with mathematical question (multiple-choice or free-form)
- **Output**: Numerical answer or answer choice
- **Domains**: Geometry, algebra, statistics, scientific reasoning

## Key Features

- 6,141 examples from 31 different datasets
- Includes IQTest, FunctionQA, and PaperQA (newly created)
- 9 MathQA and 19 VQA datasets from literature
- Tests logical reasoning on puzzle figures
- Tests algebraic reasoning over functional plots
- Tests scientific reasoning with academic paper figures

## Evaluation Notes

- Default configuration uses **0-shot** evaluation on testmini split
- Supports both multiple-choice and free-form questions
- Answers should be in `\\boxed{}` format without units
- Uses numeric equivalence checking for answer comparison
- Chain-of-Thought (CoT) prompting for multiple-choice questions
""",
        metric_list=[{'acc': {'numeric': True}}],
        eval_split='testmini',
        prompt_template=OPEN_PROMPT,
    )
)
class MathVistaAdapter(ImageChoiceAdapter):
    choice_prompt_template = MULT_CHOICE_PROMPT
    answer_parser_version = MULTI_CHOICE_ANSWER_PARSER_VERSION

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        if not isinstance(self.shuffle_choices, bool):
            raise ValueError(
                'MathVista shuffle_choices must be a boolean. Set the top-level seed to control shuffling.'
            )

    def record_to_sample(self, record: Dict[str, Any]) -> Sample:
        content_list, answers_list = MathVistaAdapter.create_content_and_answers_list(record)

        if record['question_type'] == 'multi_choice':
            label_answer = self.get_option_label(answers_list, record['answer'])
            return Sample(
                input=[ChatMessageUser(content=content_list)],
                choices=answers_list,
                target=label_answer,
                metadata={
                    'question_type': record['question_type'],
                    'answer_type': record['answer_type'],
                    **record['metadata'],
                    **({'question': record['question']} if self.shuffle_choices else {}),
                },
            )
        elif record['question_type'] == 'free_form':
            return Sample(
                input=[ChatMessageUser(content=content_list)],
                target=record['answer'],
                metadata={
                    'precision': record['precision'],
                    'question_type': record['question_type'],
                    'answer_type': record['answer_type'],
                    **record['metadata'],
                },
            )
        else:
            raise ValueError(f'Unexpected question_type: {record["question_type"]}')

    def get_option_label(self, options, value):
        try:
            index = options.index(value)
            return chr(ord('A') + index)
        except ValueError:
            logger.warning(f"Answer '{value}' not found in options: {options}. This may cause evaluation issues.")
            return value

    @staticmethod
    def create_content_and_answers_list(
        record: dict[str, Any],
    ) -> tuple[list[Content], list[str]]:
        """
        Create a list of content elements and a list of answers from a record.

        Args:
            record (dict): The record containing question, images, and options.


        Returns:
            tuple: A tuple containing:
                - content_list (list): A list of content elements (text and images).
                - answers_list (list): A list of possible answers (for multiple-choice questions).
        """
        question_type = record['question_type']
        if question_type == MULTI_CHOICE_TYPE:
            answers_list = record['choices']
            input_text = prompt(question=record['question'], choices=answers_list, template=MULT_CHOICE_PROMPT)
            content_list: list[Content] = [ContentText(text=input_text)]
        else:
            answers_list: list[str] = []
            content_list: list[Content] = [ContentText(text=OPEN_PROMPT.format(question=record['question']))]
        image = record['decoded_image']
        if image:
            image_base64 = bytes_to_base64(image['bytes'], format='jpg', add_header=True)
            content_list.append(ContentImage(image=image_base64))
        return content_list, answers_list

    def extract_answer(self, prediction: str, task_state):
        from evalscope.metrics.math.parser import extract_answer

        if task_state.metadata.get('question_type') == 'multi_choice':
            from evalscope.utils.multi_choices import parse_answers

            return ''.join(sorted(parse_answers(task_state, completion=prediction)))
        return extract_answer(prediction, strip_empty_boxes=True)

    def match_score(
        self, original_prediction: str, filtered_prediction: str, reference: str, task_state: TaskState
    ) -> Score:
        """Keep categorical answers exact; round free-form floats before Math-Verify."""
        if task_state.metadata.get('question_type') == 'multi_choice':
            return Score(
                prediction=original_prediction,
                extracted_prediction=filtered_prediction,
                value={'accuracy': float(bool(filtered_prediction) and filtered_prediction == reference)},
            )
        if (
            task_state.metadata.get('question_type') == OPEN_TYPE
            and task_state.metadata.get('answer_type') == 'float'
            and task_state.metadata.get('precision') is not None
        ):
            try:
                filtered_prediction = str(
                    round(float(filtered_prediction.strip()), int(task_state.metadata['precision']))
                )
            except (ValueError, TypeError):
                pass
        return super().match_score(original_prediction, filtered_prediction, reference, task_state)
