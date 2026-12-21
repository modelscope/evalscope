import json
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List

from evalscope.api.benchmark import BenchmarkMeta, MultiChoiceAdapter
from evalscope.api.dataset import Sample
from evalscope.api.registry import register_benchmark
from evalscope.constants import Tags
from evalscope.utils.multi_choices import MultipleChoiceTemplate

DESCRIPTION = """
## Overview

MathQA is a large-scale dataset for mathematical word problem solving, gathered by annotating the AQuA-RAT dataset with fully-specified operational programs using a new representation language. It contains diverse math problems requiring multi-step reasoning.

## Task Description

- **Task Type**: Mathematical Reasoning (Multiple-Choice)
- **Input**: Math word problem with multiple answer choices
- **Output**: Correct answer with chain-of-thought reasoning
- **Difficulty**: Varied (elementary to intermediate level)

## Key Features

- Annotated with executable operational programs
- Tests quantitative reasoning and problem-solving skills
- Diverse mathematical topics and question formats
- Multiple-choice format with structured solutions
- Useful for evaluating mathematical reasoning capabilities

## Evaluation Notes

- Default configuration uses **0-shot** evaluation
- Uses Chain-of-Thought (CoT) prompting for reasoning
- Evaluates on test split
- Simple accuracy metric
- Reasoning steps available in metadata
- The hosted dataset cuts options at their first comma (`1,250` became `1`) and leaves list quotes in others. Both are repaired for the test and validation splits, using the options of the official MathQA release
"""

# Official options of the test and validation questions whose hosted options were cut at a comma, by question.
# Source: https://math-qa.github.io/math-QA/data/MathQA.zip
TRUNCATED_OPTIONS_FILE = Path(__file__).with_name('truncated_options.json')


@lru_cache(maxsize=1)
def _load_truncated_options() -> Dict[str, List[str]]:
    return json.loads(TRUNCATED_OPTIONS_FILE.read_text(encoding='utf-8'))


def repair_choices(question: str, choices: List[str]) -> List[str]:
    """Return the official options for a hosted record whose options were damaged by the dataset conversion."""
    official = _load_truncated_options().get(question)
    if official is not None:
        return list(official)
    # Options released as a printed list (`['a ) 8', ..., 'e ) 5']`) kept the quotes and the closing bracket.
    if choices and choices[-1].endswith("']"):
        return [choice.removesuffix(']').removesuffix("'") for choice in choices]
    return choices


@register_benchmark(
    BenchmarkMeta(
        name='math_qa',
        pretty_name='MathQA',
        tags=[Tags.REASONING, Tags.MATH, Tags.MULTIPLE_CHOICE],
        description=DESCRIPTION.strip(),
        dataset_id='extraordinarylab/math-qa',
        hf_dataset_id='extraordinarylab/math-qa',
        metric_list=['acc'],
        few_shot_num=0,
        train_split=None,
        eval_split='test',
        prompt_template=MultipleChoiceTemplate.SINGLE_ANSWER_COT,
        evaluation_version='v1.1',
    )
)
class MathQAAdapter(MultiChoiceAdapter):
    def record_to_sample(self, record: Dict[str, Any]) -> Sample:
        return Sample(
            input=record['question'],
            choices=repair_choices(record['question'], record['choices']),
            target=record['answer'],
            metadata={'reasoning': record['reasoning']},
        )
