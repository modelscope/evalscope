# Copyright (c) Alibaba, Inc. and its affiliates.

import re
from typing import Any, Dict

from evalscope.api.benchmark import BenchmarkMeta, DefaultDataAdapter
from evalscope.api.dataset import Sample
from evalscope.api.evaluator import TaskState
from evalscope.api.registry import register_benchmark
from evalscope.constants import Tags

from .cot_prompts import COT_PROMPTS

# BBH multiple choice subset list
MULTIPLE_CHOICE = 'multiple_choice'
MULTIPLE_CHOICE_LIST = [
    'temporal_sequences',
    'disambiguation_qa',
    'date_understanding',
    'tracking_shuffled_objects_three_objects',
    'penguins_in_a_table',
    'geometric_shapes',
    'snarks',
    'ruin_names',
    'tracking_shuffled_objects_seven_objects',
    'tracking_shuffled_objects_five_objects',
    'logical_deduction_three_objects',
    'hyperbaton',
    'logical_deduction_five_objects',
    'logical_deduction_seven_objects',
    'movie_recommendation',
    'salient_translation_error_detection',
    'reasoning_about_colored_objects',
]

# The free form subset list of BBH dataset
FREE_FORM = 'free_form'
FREE_FORM_LIST = [
    'multistep_arithmetic_two',
    'navigate',
    'dyck_languages',
    'word_sorting',
    'sports_understanding',
    'boolean_expressions',
    'object_counting',
    'formal_fallacies',
    'causal_judgement',
    'web_of_lies',
]

# BBH sub-task type
TASK_TYPE = 'task_type'
SUBSET_LIST = MULTIPLE_CHOICE_LIST + FREE_FORM_LIST

PROMPT_TEMPLATE = """
Q: {question}
A: Let's think step by step. Put your final answer in the format of "So the answer is [ANSWER]" (without quotes and markdown) where [ANSWER] is the answer to the problem.
""".lstrip()  # noqa: E501

FEWSHOT_TEMPLATE = (
    """
{fewshot}

""".lstrip()
    + PROMPT_TEMPLATE
)


@register_benchmark(
    BenchmarkMeta(
        name='bbh',
        pretty_name='BBH',
        dataset_id='evalscope/bbh',
        hf_dataset_id='lukaemon/bbh',
        tags=[Tags.REASONING],
        description="""
## Overview

BBH (BIG-Bench Hard) is a subset of 23 challenging tasks from the BIG-Bench benchmark that are specifically selected because language models initially struggled with them. These tasks require complex reasoning abilities that benefit from Chain-of-Thought (CoT) prompting.

## Task Description

- **Task Type**: Mixed (Multiple-Choice and Free-Form)
- **Input**: Task-specific questions requiring reasoning
- **Output**: Answers in specified format
- **Subsets**: 27 reasoning tasks divided into multiple-choice (17) and free-form (10)

## Key Features

- 27 challenging reasoning tasks from BIG-Bench
- Multiple-choice tasks: temporal sequences, disambiguation, logical deduction, etc.
- Free-form tasks: arithmetic, navigation, boolean expressions, etc.
- Each task comes with curated Chain-of-Thought examples
- Designed to test advanced reasoning capabilities

## Evaluation Notes

- Default configuration uses **3-shot** with CoT prompting (recommended)
- CoT prompts are pre-defined for each subset in `cot_prompts.py`
- Answers should follow the format: "So the answer is [ANSWER]"
- Setting `few_shot_num=0` disables few-shot examples
- Multiple-choice answers are normalized to single letters (A, B, C, etc.)
""",
        subset_list=SUBSET_LIST,
        few_shot_num=3,
        few_shot_mode='fixed',
        allowed_few_shot_nums=(0, 3),
        train_split=None,
        eval_split='test',
        metric_list=['acc'],
        evaluation_version='v1.2',
        prompt_template=PROMPT_TEMPLATE,
        few_shot_prompt_template=FEWSHOT_TEMPLATE,
    )
)
class BBHAdapter(DefaultDataAdapter):
    """
    Adapter for BBH free-form and multiple-choices sub-tasks.
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)

    def record_to_sample(self, record: Dict[str, Any]) -> Sample:
        input = record['input']
        target = record['target'].strip()

        # Determine task type based on subset name
        task_type = None
        subset_name = self.current_subset_name
        if subset_name in MULTIPLE_CHOICE_LIST:
            task_type = MULTIPLE_CHOICE
            # '(A)' -> 'A'. Free-form targets keep their brackets: in dyck_languages they are the answer.
            target = target.replace('(', '').replace(')', '').strip()
        elif subset_name in FREE_FORM_LIST:
            task_type = FREE_FORM

        metadata = {TASK_TYPE: task_type}

        return Sample(input=input, target=target, metadata=metadata, subset_key=subset_name)

    def format_fewshot_template(self, fewshot: str, sample: Sample) -> str:
        subset_name = sample.subset_key
        if subset_name:
            fewshot = COT_PROMPTS.get(subset_name, fewshot).strip()
        return self.few_shot_prompt_template.format(
            fewshot=fewshot,
            question=sample.input,
        )

    def extract_answer(self, prediction: str, task_state: TaskState):
        task_type = task_state.metadata.get(TASK_TYPE)

        if task_type == MULTIPLE_CHOICE:
            return self._extract_mc_answer(prediction)
        elif task_type == FREE_FORM:
            return self._extract_ff_answer(prediction)
        else:
            return prediction.strip()

    @staticmethod
    def _answer_line(ans: str, *, multiple_choice: bool = False) -> str:
        """Skip trailing explanations that repeat the answer marker without giving an answer."""
        markers = re.finditer(r'(?im)(?:\b(so\s+)?the\s+|^[ \t]*)answer\s+is(?:[ \t]*[:：]\s*|\s+)', ans)
        answer = ans.strip().split('\n', 1)[0].strip().removesuffix('.').strip()
        short_answer = re.compile(r'(?i:yes|no|true|false|valid|invalid)|[+-]?\d+|[)\]}> ]+')
        for marker in markers:
            line = ans[marker.end() :].split('\n', 1)[0].strip().removesuffix('.').strip()
            if not line:
                continue
            if multiple_choice:
                # Match the choice after a first-person lead-in, before any rejected alternatives.
                selection = re.sub(
                    r"^I(?:(?:['’]m| am) not sure,? but| (?:think|believe)| (?:would )?(?:choose|pick))\s+",
                    '',
                    line,
                )
                choice = re.match(r'(?:\*\*)?(?:(?i:option)\s+)?(?:\(([A-Z])\)|\[([A-Z])\]|([A-Z])\b)', selection)
                if choice:
                    answer = choice.group(1) or choice.group(2) or choice.group(3)
                elif marker.group(1):
                    answer = line
            elif line.startswith(answer + ', '):
                # A restatement followed by an explanation is not a correction.
                continue
            # A repeated marker can explain an answer ("shown in ...", "supported by ...")
            # even with the canonical "So" prefix. Preserve plain word-list corrections.
            elif ans[: marker.start()].strip() and re.match(
                r'(?i)(?:(?:in)?correct(?:$| because\b)|based on\b|'
                r'(?:given|obtained|determined|calculated|found|produced|derived|shown|supported|explained) '
                r'(?:by|from|in|using|via)\b)',
                line.strip('*'),
            ):
                continue
            elif (
                marker.group(1)
                or short_answer.fullmatch(line.strip('*'))
                or not short_answer.fullmatch(answer.strip('*'))
            ):
                answer = line
        return answer

    @classmethod
    def _extract_mc_answer(cls, ans: str) -> str:
        """
        Extract normalized answer for BBH multiple-choice tasks.
        Handles formats like:
        - "answer is (A)"
        - "The answer is A."
        - Extra text after answer.
        Prefer the last answer marker followed by a choice.
        """
        ans = cls._answer_line(ans, multiple_choice=True)

        # Capture uppercase letter inside parentheses (A) (B) ...
        match = re.search(r'\(([A-Z])\)', ans)
        if match:
            return match.group(1)

        # Capture single uppercase letter
        match = re.search(r'\b([A-Z])\b', ans)
        if match:
            return match.group(1)

        return ans

    @classmethod
    def _extract_ff_answer(cls, ans: str):
        """
        Extract the normalized answer for BBH free-form tasks.
        Handles patterns like:
        - "answer is XXX."
        - "The answer is **valid**."
        - Extra trailing dots / line breaks.
        - Bold-marked answers (**xxx**).
        Prefer the last answer marker followed by an answer.
        """
        ans = cls._answer_line(ans)

        # If answer is in bold (**xxx**), prefer the content inside
        match = re.search(r'\*\*(.*?)\*\*', ans)
        if match:
            ans = match.group(1).strip()

        return ans
