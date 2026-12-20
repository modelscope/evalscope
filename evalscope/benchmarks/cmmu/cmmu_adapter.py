from typing import Any, Dict, List

from pydantic import BaseModel, Field

from evalscope.api.benchmark import BenchmarkMeta, VisionLanguageAdapter
from evalscope.api.dataset import Sample
from evalscope.api.evaluator import TaskState
from evalscope.api.judge import JudgeCase, JudgeContext, JudgeDefinition, JudgeRequest, OutputContract, ReducedVerdict
from evalscope.api.messages import ChatMessageSystem, ChatMessageUser, Content, ContentImage, ContentText
from evalscope.api.metric import Score
from evalscope.api.registry import register_benchmark
from evalscope.constants import ScoringPolicy, Tags
from evalscope.utils.io_utils import bytes_to_base64
from evalscope.utils.logger import get_logger
from evalscope.utils.multi_choices import (
    MULTI_CHOICE_ANSWER_PARSER_VERSION,
    MultipleChoiceTemplate,
    answer_character,
    parse_answers_zh,
    prompt,
)

logger = get_logger()


class CmmuGrade(BaseModel):
    """The judge's required reply: a proportion of correctly answered blanks, plus its reasoning."""

    correct: float = Field(ge=0.0, le=1.0)
    analysis: str = ''


# The judge prompt requires exactly this JSON object as the whole reply.
GRADE_CONTRACT = OutputContract(schema_model=CmmuGrade)

SUBSET_LIST = ['biology', 'chemistry', 'geography', 'history', 'math', 'physics', 'politics']

MULT_CHOICE_PROMPT = MultipleChoiceTemplate.CHINESE_SINGLE_ANSWER_TEMPLATE_COT
MULTIPLE_RESPONSE_PROMPT = MultipleChoiceTemplate.CHINESE_MULTIPLE_ANSWER_TEMPLATE_COT

FILL_IN_BLANK_PROMPT = """逐步解决以下填空问题。这包括多个问题，按照"问题(1): $QUESTION_1 问题(2): $QUESTION_2 问题(3): $QUESTION_3..."的格式（不含引号）$QUESTION-X（X指一个数字）代表一个具体的问题

{question}

记住在最后单独一行写上你的答案，格式为"答案(X): [ANSWER_X]"（不含引号），其中[ANSWER_X]是对应X号问题(QUESTION-X)的答案。
"""  # noqa: E501

MULTI_CHOICE_TYPE = 'multiple-choice'
MULTIPLE_RESPONSE_TYPE = 'multiple-response'
FILL_IN_BLANK_TYPE = 'fill-in-the-blank'


@register_benchmark(
    BenchmarkMeta(
        evaluation_version='v1.2',
        name='cmmu',
        pretty_name='CMMU',
        dataset_id='evalscope/CMMU',
        hf_dataset_id='BAAI/CMMU',
        tags=[Tags.KNOWLEDGE, Tags.QA, Tags.MULTIPLE_CHOICE, Tags.MULTI_MODAL],
        description="""
## Overview

CMMU is a novel Chinese multi-modal benchmark designed to evaluate domain-specific knowledge across seven foundational subjects: math, biology, physics, chemistry, geography, politics, and history. It tests multimodal understanding in Chinese educational contexts.

## Task Description

- **Task Type**: Chinese Multimodal Educational QA
- **Input**: Image + question in Chinese
- **Output**: Answer (multiple-choice, multiple-response, or fill-in-blank)
- **Language**: Chinese

## Key Features

- Seven foundational subjects
- Multiple question types (multiple-choice, multiple-response, fill-in-blank)
- Chinese K-12 educational content
- Tests domain-specific visual reasoning
- Diverse question formats

## Evaluation Notes

- Default configuration uses **0-shot** evaluation
- Evaluates on validation split
- Numeric accuracy metric
- Chain-of-thought prompting for reasoning
""",
        subset_list=SUBSET_LIST,
        metric_list=[{'acc': {'numeric': True}}],
        default_subset='default',
        eval_split='val',
        prompt_template=MULT_CHOICE_PROMPT,
    )
)
class CMMUAdapter(VisionLanguageAdapter):
    answer_parser_version = MULTI_CHOICE_ANSWER_PARSER_VERSION
    scoring_policy = ScoringPolicy.JUDGE_DEFAULT

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if not isinstance(self.shuffle_choices, bool):
            raise ValueError(
                f'{self.name} shuffle_choices must be a boolean. Use the top-level seed for reproducible shuffling.'
            )
        if self.shuffle_choices:
            raise ValueError(
                f'Set shuffle_choices=False for {self.name} because its answer options are rendered into the question '
                'text.'
            )
        self.reformat_subset = True

    def record_to_sample(self, record: Dict[str, Any]) -> Sample:
        content_list, answers_list = CMMUAdapter.create_content_and_answers_list(record)

        metadata: Dict[str, Any] = {
            'type': record.get('type'),
            'grade_band': record.get('grade_band'),
            'difficulty': record.get('difficulty'),
            'split': record.get('split'),
            'subject': record.get('subject'),
            'sub_questions': record.get('sub_questions'),
            'solution_info': record.get('solution_info'),
            'id': record.get('id'),
        }

        question_type = record.get('type')
        if question_type == FILL_IN_BLANK_TYPE:
            target_str = '\n'.join(f'答案 ({i + 1}): {ans}' for i, ans in enumerate(record['answer']))
            return Sample(
                input=[ChatMessageUser(content=content_list)],
                target=target_str,
                subset_key=record['subject'],
                metadata=metadata,
            )
        else:
            if len(record['answer']) > 0:
                target_str = record['answer'][0]
            else:
                target_str = ''
            return Sample(
                input=[ChatMessageUser(content=content_list)],
                target=target_str,
                choices=answers_list,
                subset_key=record['subject'],
                metadata=metadata,
            )

    def extract_answer(self, prediction, task_state):
        question_type = task_state.metadata['type']
        if question_type in [MULTI_CHOICE_TYPE, MULTIPLE_RESPONSE_TYPE]:
            is_multi_answer = question_type == MULTIPLE_RESPONSE_TYPE
            answers = parse_answers_zh(task_state, multiple_correct=is_multi_answer, completion=prediction)
            multi_answer = ''.join(sorted(list(answers)))
            return multi_answer
        else:
            from evalscope.metrics.math.parser import extract_answer

            return extract_answer(prediction)

    def match_score(
        self, original_prediction: str, filtered_prediction: str, reference: str, task_state: TaskState
    ) -> Score:
        """Preserve exact categorical scoring on the rule path as well as the judge path."""
        if task_state.metadata['type'] in (MULTI_CHOICE_TYPE, MULTIPLE_RESPONSE_TYPE):
            return Score(
                prediction=original_prediction,
                extracted_prediction=filtered_prediction,
                value={'accuracy': float(bool(filtered_prediction) and filtered_prediction == reference)},
            )
        return super().match_score(original_prediction, filtered_prediction, reference, task_state)

    def judge_definition(self, context: JudgeContext) -> JudgeDefinition:
        if context.task_state.metadata['type'] in (MULTI_CHOICE_TYPE, MULTIPLE_RESPONSE_TYPE):
            return JudgeDefinition.skip(
                Score(
                    extracted_prediction=context.filtered_prediction,
                    prediction=context.original_prediction,
                    value={'acc': 1.0 if context.filtered_prediction == context.reference else 0.0},
                    main_score_name='acc',
                ),
                reason='deterministic_choice_scoring',
            )

        def request(case, placement, completed_cases, judge_context) -> JudgeRequest:
            from .prompt import EVALUATION_SYSTEM_PROMPT, EVALUATION_USER_TEMPLATE

            prompt_text = EVALUATION_USER_TEMPLATE.format(
                question=judge_context.task_state.input_text,
                target=judge_context.reference,
                predicted_answer=judge_context.original_prediction,
            )
            return JudgeRequest(
                messages=[ChatMessageSystem(content=EVALUATION_SYSTEM_PROMPT), ChatMessageUser(content=prompt_text)]
            )

        def reduce(case_verdicts, judge_context) -> ReducedVerdict:
            grade = case_verdicts[0].value
            return ReducedVerdict(value={'acc': grade.correct}, metadata={'analysis': grade.analysis})

        def finalize(score, review, judge_context) -> Score:
            for observation in review.valid_observations:
                score.metadata.update(observation.reduced.metadata)
            return score

        return JudgeDefinition.workflow(
            cases=[JudgeCase(case_id='grade', output_contract=GRADE_CONTRACT)],
            request=request,
            reduce=reduce,
            main_score_name='acc',
            finalize=finalize,
        )

    @staticmethod
    def create_content_and_answers_list(record: Dict[str, Any]) -> tuple[List[Content], List[str]]:
        """
        Create a list of content elements and a list of answers from a record.

        Args:
            record (dict): The record containing question, images, and options.


        Returns:
            tuple: A tuple containing:
                - content_list (list): A list of content elements (text and images).
                - answers_list (list): A list of possible answers (for multiple-choice questions).
        """
        question_type = record['type']

        if question_type == MULTI_CHOICE_TYPE:
            answers_list: List[str] = record['options']
            input_text = prompt(question=record['question_info'], choices=answers_list, template=MULT_CHOICE_PROMPT)
            content_list: List[Content] = [ContentText(text=input_text)]
        elif question_type == MULTIPLE_RESPONSE_TYPE:
            answers_list: List[str] = record['options']
            input_text = prompt(
                question=record['question_info'], choices=answers_list, template=MULTIPLE_RESPONSE_PROMPT
            )
            content_list: List[Content] = [ContentText(text=input_text)]
        else:
            answers_list: List[str] = []
            sub_questions_str = '\n'.join(f'问题 ({i + 1}): {q}' for i, q in enumerate(record['sub_questions']))
            open_question = record['question_info'] + sub_questions_str
            content_list: List[Content] = [ContentText(text=FILL_IN_BLANK_PROMPT.format(question=open_question))]

        image = record.get('image')
        if image:
            image_base64 = bytes_to_base64(image['bytes'], format='png', add_header=True)
            content_list.append(ContentImage(image=image_base64))

        return content_list, answers_list
