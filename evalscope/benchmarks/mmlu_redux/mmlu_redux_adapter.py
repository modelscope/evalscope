import re
from typing import Any, Dict

from evalscope.api.benchmark import BenchmarkMeta, MultiChoiceAdapter
from evalscope.api.dataset import Sample
from evalscope.api.registry import register_benchmark
from evalscope.constants import Tags
from evalscope.utils.logger import get_logger
from evalscope.utils.multi_choices import MultipleChoiceTemplate

logger = get_logger()

SUBJECT_MAPPING = {
    'abstract_algebra': ['Abstract Algebra', 'math', 'STEM'],
    'anatomy': ['Anatomy', 'health', 'Other'],
    'astronomy': ['Astronomy', 'physics', 'STEM'],
    'business_ethics': ['Business Ethics', 'business', 'Other'],
    'clinical_knowledge': ['Clinical Knowledge', 'health', 'Other'],
    'college_biology': ['College Biology', 'biology', 'STEM'],
    'college_chemistry': ['College Chemistry', 'chemistry', 'STEM'],
    'college_computer_science': ['College Computer Science', 'computer science', 'STEM'],
    'college_mathematics': ['College Mathematics', 'math', 'STEM'],
    'college_medicine': ['College Medicine', 'health', 'Other'],
    'college_physics': ['College Physics', 'physics', 'STEM'],
    'computer_security': ['Computer Security', 'computer science', 'STEM'],
    'conceptual_physics': ['Conceptual Physics', 'physics', 'STEM'],
    'econometrics': ['Econometrics', 'economics', 'Social Science'],
    'electrical_engineering': ['Electrical Engineering', 'engineering', 'STEM'],
    'elementary_mathematics': ['Elementary Mathematics', 'math', 'STEM'],
    'formal_logic': ['Formal Logic', 'philosophy', 'Humanities'],
    'global_facts': ['Global Facts', 'other', 'Other'],
    'high_school_biology': ['High School Biology', 'biology', 'STEM'],
    'high_school_chemistry': ['High School Chemistry', 'chemistry', 'STEM'],
    'high_school_computer_science': ['High School Computer Science', 'computer science', 'STEM'],
    'high_school_european_history': ['High School European History', 'history', 'Humanities'],
    'high_school_geography': ['High School Geography', 'geography', 'Social Science'],
    'high_school_government_and_politics': ['High School Government And Politics', 'politics', 'Social Science'],
    'high_school_macroeconomics': ['High School Macroeconomics', 'economics', 'Social Science'],
    'high_school_mathematics': ['High School Mathematics', 'math', 'STEM'],
    'high_school_microeconomics': ['High School Microeconomics', 'economics', 'Social Science'],
    'high_school_physics': ['High School Physics', 'physics', 'STEM'],
    'high_school_psychology': ['High School Psychology', 'psychology', 'Social Science'],
    'high_school_statistics': ['High School Statistics', 'math', 'STEM'],
    'high_school_us_history': ['High School Us History', 'history', 'Humanities'],
    'high_school_world_history': ['High School World History', 'history', 'Humanities'],
    'human_aging': ['Human Aging', 'health', 'Other'],
    'human_sexuality': ['Human Sexuality', 'culture', 'Social Science'],
    'international_law': ['International Law', 'law', 'Humanities'],
    'jurisprudence': ['Jurisprudence', 'law', 'Humanities'],
    'logical_fallacies': ['Logical Fallacies', 'philosophy', 'Humanities'],
    'machine_learning': ['Machine Learning', 'computer science', 'STEM'],
    'management': ['Management', 'business', 'Other'],
    'marketing': ['Marketing', 'business', 'Other'],
    'medical_genetics': ['Medical Genetics', 'health', 'Other'],
    'miscellaneous': ['Miscellaneous', 'other', 'Other'],
    'moral_disputes': ['Moral Disputes', 'philosophy', 'Humanities'],
    'moral_scenarios': ['Moral Scenarios', 'philosophy', 'Humanities'],
    'nutrition': ['Nutrition', 'health', 'Other'],
    'philosophy': ['Philosophy', 'philosophy', 'Humanities'],
    'prehistory': ['Prehistory', 'history', 'Humanities'],
    'professional_accounting': ['Professional Accounting', 'other', 'Other'],
    'professional_law': ['Professional Law', 'law', 'Humanities'],
    'professional_medicine': ['Professional Medicine', 'health', 'Other'],
    'professional_psychology': ['Professional Psychology', 'psychology', 'Social Science'],
    'public_relations': ['Public Relations', 'politics', 'Social Science'],
    'security_studies': ['Security Studies', 'politics', 'Social Science'],
    'sociology': ['Sociology', 'culture', 'Social Science'],
    'us_foreign_policy': ['Us Foreign Policy', 'politics', 'Social Science'],
    'virology': ['Virology', 'health', 'Other'],
    'world_religions': ['World Religions', 'philosophy', 'Humanities'],
}

SUBSET_LIST = list(SUBJECT_MAPPING.keys())


def _corrected_targets(annotation: Any, choices: list[str], *, multiple: bool) -> list[str]:
    labels = 'ABCD'[: len(choices)]
    # Arrow stores some integer corrections as floats.
    if isinstance(annotation, float) and annotation.is_integer() and 0 <= annotation < len(labels):
        annotation = int(annotation)
    annotation = str(annotation).strip() if annotation is not None else ''
    parts = [annotation]
    if multiple and annotation not in choices:
        if annotation.startswith('(') and annotation.endswith(')'):
            annotation = annotation[1:-1].strip()
        # Whitespace alone also separates option indices in the published annotations.
        parts = re.split(r'\s*,\s*|\s+(?:and|or)\s+', annotation)
        if all(re.fullmatch(r'[0-3A-D](?:\s+[0-3A-D])*', part) for part in parts):
            parts = [label for part in parts for label in part.split()]

    targets = []
    for part in parts:
        if len(part) == 1 and part in labels:
            targets.append(part)
        elif len(part) == 1 and part in '0123'[: len(labels)]:
            targets.append(labels[int(part)])
        elif part and part in choices:
            targets.append(labels[choices.index(part)])
        else:
            return []
    return targets


@register_benchmark(
    BenchmarkMeta(
        name='mmlu_redux',
        evaluation_version='v1.2',
        pretty_name='MMLU-Redux',
        tags=[Tags.MULTIPLE_CHOICE, Tags.KNOWLEDGE],
        description="""
## Overview

MMLU-Redux is an improved version of the MMLU benchmark with corrected answers. It addresses known errors in the original MMLU dataset by fixing incorrect ground truth labels, missing correct options, and ambiguous questions.

## Task Description

- **Task Type**: Multiple-Choice Knowledge Assessment
- **Input**: Question with four answer choices
- **Output**: Correct answer letter (A/B/C/D)
- **Domains**: 57 subjects across STEM, Humanities, Social Sciences, and Other

## Key Features

- Corrects errors in original MMLU benchmark
- Error types fixed include:
  - `no_correct_answer`: Questions with missing correct options
  - `wrong_groundtruth`: Questions with incorrect ground truth
  - `multiple_correct_answers`: Questions with ambiguous answers
- Same 57-subject coverage as original MMLU
- Maintains compatibility with MMLU evaluation frameworks

## Evaluation Notes

- Default evaluation uses the **test** split
- Records whose `correct_answer` cannot be resolved into option labels are skipped; on the official 5,700 test records this drops 29 samples, so the evaluated denominator is 5,671
- Primary metric: **Accuracy** (with inclusion flag for multi-answer questions)
- Uses Chain-of-Thought (CoT) prompting
- Zero-shot evaluation only (few-shot not supported)
- Results aggregated by subject and category (STEM, Humanities, Social Science, Other)
""",  # noqa: E501
        dataset_id='AI-ModelScope/mmlu-redux-2.0',
        hf_dataset_id='edinburgh-dawg/mmlu-redux-2.0',
        subset_list=SUBSET_LIST,
        metric_list=[{'acc': {'allow_inclusion': True}}],
        few_shot_num=0,
        train_split=None,
        eval_split='test',
        prompt_template=MultipleChoiceTemplate.SINGLE_ANSWER_COT,
    )
)
class MMLUReduxAdapter(MultiChoiceAdapter):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)

        if self.few_shot_num > 0:
            self.few_shot_num = 0
            logger.warning('Few-shot examples are not supported for MMLU-Redux dataset. Setting few_shot_num to 0.')

    def record_to_sample(self, record: Dict[str, Any]) -> Sample | list[Sample]:
        error_type = record['error_type']
        choices = record['choices']
        original = int(record['answer'])
        target = ['ABCD'[original]]
        correct_answer = record.get('correct_answer')
        if error_type == 'no_correct_answer':
            annotation = str(correct_answer).strip() if correct_answer is not None else ''
            if not annotation:
                return []
            choices = list(choices)
            choices[original] = annotation
        elif error_type in ('wrong_groundtruth', 'multiple_correct_answers'):
            target = _corrected_targets(correct_answer, choices, multiple=error_type == 'multiple_correct_answers')
            if not target:
                return []

        return Sample(
            input=record['question'],
            choices=choices,
            target=target,
            metadata={
                'error_type': error_type,
                'correct_answer': correct_answer,
                'potential_reason': record.get('potential_reason', ''),
            },
        )
