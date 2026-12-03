# flake8: noqa: E501
from typing import Any, Dict, List, Literal

from pydantic import BaseModel, Field

from evalscope.api.benchmark import BenchmarkMeta, VisionLanguageAdapter
from evalscope.api.dataset import Sample
from evalscope.api.judge import JudgeCase, JudgeContext, JudgeDefinition, JudgeRequest, OutputContract, ReducedVerdict
from evalscope.api.messages import ChatMessageUser, Content, ContentImage, ContentText
from evalscope.api.metric.scorer import AggScore, SampleScore
from evalscope.api.metric.semantics import MetricSelector
from evalscope.api.registry import register_benchmark
from evalscope.constants import ScoringPolicy, Tags
from evalscope.utils.io_utils import convert_image_base64_format
from evalscope.utils.logger import get_logger

logger = get_logger()


class Grade(BaseModel):
    reasoning: str = ''
    verdict: Literal['A', 'B', 'C']


GRADE_CONTRACT = OutputContract(schema_model=Grade)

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
        name='simple_vqa',
        pretty_name='SimpleVQA',
        dataset_id='m-a-p/SimpleVQA',
        hf_dataset_id='m-a-p/SimpleVQA',
        tags=[Tags.REASONING, Tags.MULTI_MODAL, Tags.QA],
        description="""
## Overview

SimpleVQA is the first comprehensive multimodal benchmark to evaluate the factuality ability of MLLMs to answer natural language short questions. It features high-quality, challenging queries with static and timeless reference answers.

## Task Description

- **Task Type**: Factual Visual Question Answering
- **Input**: Image + factual question
- **Output**: Short factual answer
- **Domains**: Factuality, visual reasoning, knowledge recall

## Key Features

- Covers multiple tasks and scenarios
- High-quality, challenging questions
- Static and timeless reference answers (no temporal dependencies)
- Straightforward evaluation methodology
- Tests genuine factual knowledge beyond pattern matching

## Evaluation Notes

- Default evaluation uses the **test** split
- Primary metric: **Accuracy** with LLM judge
- Three-grade evaluation: CORRECT, INCORRECT, NOT_ATTEMPTED
- LLM judge uses detailed grading rubric for semantic matching
- Rich metadata includes language, source, and atomic facts
""",
        metric_list=['is_correct', 'is_incorrect', 'is_not_attempted', 'accuracy_given_attempted', 'f1'],
        primary_metric=MetricSelector(name='is_correct', aggregation='mean'),
        evaluation_version='v1.1',
        eval_split='test',
        prompt_template='Answer the question:\n\n{question}',
    )
)
class SimpleVQAAdapter(VisionLanguageAdapter):
    scoring_policy = ScoringPolicy.JUDGE_ONLY

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        dataset_args = self._task_config.dataset_args.get(self.name, {}) if self._task_config else {}
        if self.aggregation == 'clipped_mean' and 'primary_metric' not in dataset_args:
            self._benchmark_meta.primary_metric = MetricSelector(name='is_correct', aggregation='clipped_mean')

    def record_to_sample(self, record: Dict[str, Any]) -> Sample:
        content_list: list[Content] = [ContentText(text=self.prompt_template.format(question=record['question']))]
        image_base64 = record['image']

        # Process image format
        processed_image_base64, image_format_str = convert_image_base64_format(image_base64)
        content_list.append(
            ContentImage(image=f'data:image/{image_format_str.lower()};base64,{processed_image_base64}')
        )
        return Sample(
            input=[ChatMessageUser(content=content_list)],
            target=record['answer'],
            metadata={
                'data_id': record['data_id'],
                'image_description': record['image_description'],
                'language': record['language'],
                'original_category': record['original_category'],
                'source': record['source'],
                'atomic_question': record['atomic_question'],
                'atomic_fact': record['atomic_fact'],
            },
        )

    def judge_definition(self, context: JudgeContext) -> JudgeDefinition:

        def request(case, placement, completed_cases, judge_context) -> JudgeRequest:
            prompt = (
                GRADER_TEMPLATE.format(
                    question=judge_context.task_state.input_text,
                    target=judge_context.reference,
                    predicted_answer=judge_context.filtered_prediction,
                )
                + case.output_contract.instruction()
            )
            return JudgeRequest(messages=[ChatMessageUser(content=prompt)])

        def reduce(case_verdicts, judge_context) -> ReducedVerdict:
            grade = case_verdicts[0].value.verdict
            return ReducedVerdict(
                value={
                    'is_correct': 1.0 if grade == 'A' else 0.0,
                    'is_incorrect': 1.0 if grade == 'B' else 0.0,
                    'is_not_attempted': 1.0 if grade == 'C' else 0.0,
                }
            )

        return JudgeDefinition.workflow(
            cases=[JudgeCase(case_id='grade', output_contract=GRADE_CONTRACT)],
            request=request,
            reduce=reduce,
            main_score_name='is_correct',
        )

    def aggregate_scores(self, sample_scores: List[SampleScore]) -> List[AggScore]:
        """Add the official corpus F1 for correct, incorrect, and abstained answers."""
        aggregates = super().aggregate_scores(sample_scores)
        valid_scores = [
            sample_score
            for sample_score in sample_scores
            if all(name in sample_score.score.value for name in ('is_correct', 'is_incorrect', 'is_not_attempted'))
        ]
        if not valid_scores:
            return aggregates

        correct = sum(sample_score.score.value['is_correct'] for sample_score in valid_scores)
        incorrect = sum(sample_score.score.value['is_incorrect'] for sample_score in valid_scores)
        # The reference scorer rounds each grade share before deriving attempted accuracy and F1.
        accuracy = round(correct / len(valid_scores), 4)
        incorrect_rate = round(incorrect / len(valid_scores), 4)
        attempted_rate = round(accuracy + incorrect_rate, 4)
        accuracy_given_attempted = accuracy / attempted_rate if attempted_rate else 0.0
        denominator = accuracy_given_attempted + accuracy
        f1 = 2 * accuracy_given_attempted * accuracy / denominator if denominator else 0.0
        aggregates.append(
            AggScore(
                score=accuracy_given_attempted,
                metric_name='accuracy_given_attempted',
                aggregation='official',
                num=len(valid_scores),
            )
        )
        aggregates.append(
            AggScore(
                score=f1,
                metric_name='f1',
                aggregation='official',
                num=len(valid_scores),
            )
        )
        return aggregates
