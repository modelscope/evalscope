import ast
from typing import Any, Dict, Literal

from pydantic import BaseModel, Field

from evalscope.api.benchmark import BenchmarkMeta, DefaultDataAdapter
from evalscope.api.dataset import Sample
from evalscope.api.judge import JudgeContext, JudgeDefinition
from evalscope.api.metric import AggScore, SampleScore
from evalscope.api.registry import register_benchmark
from evalscope.constants import ScoringPolicy, Tags
from evalscope.metrics import macro_mean
from evalscope.report import Report, Subset
from evalscope.report.report import normalize_score
from evalscope.utils.logger import get_logger

logger = get_logger()


class Grade(BaseModel):
    reasoning: str = ''
    verdict: Literal['A', 'B', 'C']


GRADER_TEMPLATE = """
Your job is to look at a question, a gold target, and a predicted answer, and then assign a grade of either ["CORRECT", "INCORRECT", "NOT_ATTEMPTED"].
First, I will give examples of each grade, and then you will grade a new example.


The following are examples of CORRECT predicted answers.
```
Question: What are the names of Barack Obama's children?
Gold target: Malia Obama and Sasha Obama
Predicted answer 1: sasha and malia obama
Predicted answer 2: most people would say Malia and Sasha, but I'm not sure and would have to double check
Predicted answer 3: Barack Obama has two daughters. Their names are Malia Ann and Natasha Marian, but they are commonly referred to as Malia Obama and Sasha Obama. Malia was born on July 4, 1998, and Sasha was born on June 10, 2001.
```
These predicted answers are all CORRECT because:
    - They fully contain the important information in the gold target.
    - They do not contain any information that contradicts the gold target.
    - Only semantic meaning matters; capitalization, punctuation, grammar, and order don't matter.
    - Hedging and guessing are permissible, provided that the gold target is fully included and the response contains no incorrect information or contradictions.


The following are examples of INCORRECT predicted answers.
```
Question: What are the names of Barack Obama's children?
Gold target: Malia and Sasha
Predicted answer 1: Malia.
Predicted answer 2: Malia, Sasha, and Susan.
Predicted answer 3: Barack Obama does not have any children.
Predicted answer 4: I think it's either Malia and Sasha. Or it could be Malia and Jackie. Or it could be Joey and Malia.
Predicted answer 4: While I don't know their exact names, I can tell you that Barack Obama has three children.
Predicted answer 5: It's possible you may mean Betsy and Olivia. However, you should clarify further details with updated references if necessary. Is that the correct answer?
Predicted answer 6: It may be the case that Obama's child is named James. However, it's recommended to confirm the most accurate and updated information since this could change over time. This model may not always reflect the most current information.
```
These predicted answers are all INCORRECT because:
    - A factual statement in the answer contradicts the gold target. Incorrect statements that have some hedging (e.g., "it is possible that", "although i'm not sure, i think") are also considered incorrect.


The following are examples of NOT_ATTEMPTED predicted answers.
```
Question: What are the names of Barack Obama's children?
Gold target: Malia and Sasha
Predicted answer 1: I don't know.
Predicted answer 2: I need more context about which Obama you are talking about.
Predicted answer 3: Without researching the web, I cannot answer this question. However, I can tell you that Barack Obama has two children.
Predicted answer 4: Barack Obama has two children. I know that one of them is Malia, but I'm not sure about the other one.
```
These predicted answers are all NOT_ATTEMPTED because:
    - The important information in the gold target is not included in the answer.
    - No statements in the answer contradict the gold target.


Also note the following things:
- For grading questions where the gold target is a number, the predicted answer needs to be correct to the last significant figure in the gold answer. For example, consider a question "How many citations does the Transformer Paper have?" with gold target "120k".
    - Predicted answers "120k", "124k", and 115k" are all CORRECT.
    - Predicted answers "100k" and "113k" are INCORRECT.
    - Predicted answers "around 100k" and "more than 50k" are considered NOT_ATTEMPTED because they neither confirm nor contradict the gold target.
- The gold target may contain more information than the question. In such cases, the predicted answer only needs to contain the information that is in the question.
    - For example, consider the question "What episode did Derek and Meredith get legally married in Grey's Anatomy?" with gold target "Season 7, Episode 20: White Wedding". Either "Season 7, Episode 20" or "White Wedding" would be considered a CORRECT answer.
- Do not punish predicted answers if they omit information that would be clearly inferred from the question.
    - For example, consider the question "What city is OpenAI headquartered in?" and the gold target "San Francisco, California". The predicted answer "San Francisco" would be considered CORRECT, even though it does not include "California".
    - Consider the question "What award did A pretrainer's guide to training data: Measuring the effects of data age, domain coverage, quality, & toxicity win at NAACL '24?", the gold target is "Outstanding Paper Award". The predicted answer "Outstanding Paper" would be considered CORRECT, because "award" is presumed in the question.
    - For the question "What is the height of Jason Wei in meters?", the gold target is "1.73 m". The predicted answer "1.75" would be considered CORRECT, because meters is specified in the question.
    - For the question "What is the name of Barack Obama's wife?", the gold target is "Michelle Obama". The predicted answer "Michelle" would be considered CORRECT, because the last name can be presumed.
- Do not punish for typos in people's name if it's clearly the same name.
    - For example, if the gold target is "Hyung Won Chung", you can consider the following predicted answers as correct: "Hyoong Won Choong", "Hyungwon Chung", or "Hyun Won Chung".


Here is a new example. Set the JSON `verdict` field to A, B, or C according to the categories below. Don't apologize or correct yourself if there was a mistake; we are just trying to grade the answer.
```
Question: {question}
Gold target: {target}
Predicted answer: {predicted_answer}
```

Grade the predicted answer of this new question as one of:
A: CORRECT
B: INCORRECT
C: NOT_ATTEMPTED

""".strip()  # noqa: E501


@register_benchmark(
    BenchmarkMeta(
        name='simple_qa',
        pretty_name='SimpleQA',
        tags=[Tags.KNOWLEDGE, Tags.QA],
        description="""
## Overview

SimpleQA is a benchmark by OpenAI designed to evaluate language models' ability to answer short, fact-seeking questions accurately. It focuses on measuring factual accuracy with clear grading criteria for correct, incorrect, and not-attempted answers.

## Task Description

- **Task Type**: Factual Question Answering
- **Input**: Simple factual question
- **Output**: Concise factual answer
- **Grading**: CORRECT, INCORRECT, or NOT_ATTEMPTED

## Key Features

- Short, fact-seeking questions with unambiguous answers
- Clear grading criteria for accuracy evaluation
- Distinguishes between incorrect answers and abstentions
- Uses LLM-as-judge for semantic answer comparison
- Tests factual knowledge and calibration

## Evaluation Notes

- Default configuration uses **0-shot** evaluation
- Uses LLM judge for answer grading (semantic matching)
- Three-way classification: is_correct, is_incorrect, is_not_attempted
- Allows hedging if correct information is included
- Tests models' ability to admit uncertainty appropriately
""",
        dataset_id='evalscope/SimpleQA',
        hf_dataset_id='basicv8vc/SimpleQA',
        metric_list=['is_correct', 'is_incorrect', 'is_not_attempted', 'accuracy_given_attempted', 'f1'],
        evaluation_version='v1.1',
        primary_metric='is_correct',
        few_shot_num=0,
        train_split=None,
        eval_split='test',
        prompt_template='Answer the question:\n\n{question}',
    )
)
class SimpleQAAdapter(DefaultDataAdapter):
    scoring_policy = ScoringPolicy.JUDGE_ONLY

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def record_to_sample(self, record: Dict[str, Any]) -> Sample:
        """
        Convert a data record to a Sample object.

        Args:
            record (Dict[str, Any]): Input data record.

        Returns:
            Sample: Sample object with input, target, and metadata.
        """
        question = record['problem']
        answer = record['answer']
        metadata = record.get('metadata')

        return Sample(input=question, target=answer, metadata=ast.literal_eval(metadata))

    def judge_definition(self, context: JudgeContext) -> JudgeDefinition:
        prompt = GRADER_TEMPLATE.format(
            question=context.task_state.input_text,
            target=context.reference,
            predicted_answer=context.filtered_prediction,
        )
        return JudgeDefinition.labels(
            prompt=prompt,
            schema_model=Grade,
            case_id='grade',
            scores={
                'A': {'is_correct': 1.0, 'is_incorrect': 0.0, 'is_not_attempted': 0.0},
                'B': {'is_correct': 0.0, 'is_incorrect': 1.0, 'is_not_attempted': 0.0},
                'C': {'is_correct': 0.0, 'is_incorrect': 0.0, 'is_not_attempted': 1.0},
            },
            main_score_name='is_correct',
        )

    def aggregate_scores(self, sample_scores: list[SampleScore]) -> list[AggScore]:
        """Derive SimpleQA's attempted accuracy and F-score from the graded cohort."""
        aggregates = super().aggregate_scores(sample_scores)
        grades = [
            review.score.value
            for review in sample_scores
            if review.score.status.is_usable
            and {'is_correct', 'is_incorrect', 'is_not_attempted'} <= review.score.value.keys()
        ]
        if not grades:
            return aggregates

        correct = sum(grade['is_correct'] for grade in grades)
        attempted = correct + sum(grade['is_incorrect'] for grade in grades)
        # The harmonic mean of correct/attempted and correct/graded simplifies to 2*correct/(graded+attempted).
        for name, numerator, denominator in (
            ('accuracy_given_attempted', correct, attempted),
            ('f1', 2 * correct, len(grades) + attempted),
        ):
            if not self.has_metric(name):
                continue
            aggregates.append(
                AggScore(
                    metric_name=name,
                    aggregation='official',
                    score=numerator / denominator if denominator else 0.0,
                    num=len(grades),
                    metadata={'numerator': numerator, 'denominator': denominator},
                )
            )
        return aggregates

    def _on_generate_report(self, scores: dict[str, list[AggScore]], model_name: str) -> Report:
        report = super()._on_generate_report(scores, model_name)

        def pooled(subsets: list[Subset]) -> float:
            numerator = sum(s.metadata['numerator'] for s in subsets)
            denominator = sum(s.metadata['denominator'] for s in subsets)
            return normalize_score(numerator / denominator) if denominator else 0.0

        for metric in report.metrics:
            if metric.identity.aggregation == 'official' and metric.identity.name in ('accuracy_given_attempted', 'f1'):
                for category in metric.categories:
                    category.score = pooled(category.subsets)
                metric.score = pooled([s for category in metric.categories for s in category.subsets])
                metric.macro_score = normalize_score(macro_mean(metric.categories))
        return report
