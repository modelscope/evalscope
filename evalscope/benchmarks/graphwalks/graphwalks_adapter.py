import json
import re
from typing import Any

from evalscope.api.benchmark import BenchmarkMeta, DefaultDataAdapter
from evalscope.api.dataset import Sample
from evalscope.api.evaluator import TaskState
from evalscope.api.metric import Score
from evalscope.api.registry import register_benchmark
from evalscope.constants import Tags

MS_DATASET_REVISION = '2d5fef95b4724ae587f5da76efbc3a51068f57ff'
HF_DATASET_REVISION = 'be6cc6ecf9b4d495b07d1ff53d2a16598e90fed7'


@register_benchmark(
    BenchmarkMeta(
        name='graphwalks',
        pretty_name='GraphWalks',
        evaluation_version='v1.0',
        dataset_id='evalscope/GraphWalks',
        dataset_revision=MS_DATASET_REVISION,
        hf_dataset_id='openai/graphwalks',
        hf_dataset_revision=HF_DATASET_REVISION,
        tags=[Tags.REASONING, Tags.LONG_CONTEXT],
        subset_list=['bfs', 'parents'],
        eval_split='train',
        few_shot_num=0,
        few_shot_mode='disabled',
        prompt_template='{question}',
        metric_list=['f1', 'precision', 'recall'],
        primary_metric='f1',
        aggregation='mean',
        description="""
## Overview

GraphWalks asks a model to read a large graph described in text and find the requested nodes.

## Task Description

- **Task Type**: Breadth-first search (BFS) and finding parent nodes
- **Input**: A directed graph and an operation to perform
- **Output**: Node IDs on the final line, such as `Final Answer: [node1, node2]`
- **Domain**: Long-context reasoning over graphs

## Key Features

- 1,150 questions across the `bfs` and `parents` subsets.
- Each official prompt includes four examples with answers.

## Evaluation Notes

- [OpenAI's grader](https://huggingface.co/datasets/openai/graphwalks/blob/be6cc6ecf9b4d495b07d1ff53d2a16598e90fed7/README.md) compares node sets using **F1** (primary), precision, and recall. An invalid final answer scores zero.
- EvalScope reports scores by task. [OpenAI's results](https://openai.com/index/gpt-4-1/) also group questions by context length.
- EvalScope loads the [ModelScope mirror](https://modelscope.cn/datasets/evalscope/GraphWalks/summary) by default. Use `--dataset-hub huggingface` for the OpenAI dataset directly.
- Prompts reach 1.75 million characters. Allow room for the full input and answer in the model's context window. Use `--limit 1` to try one question per subset.
""",
    )
)
class GraphWalksAdapter(DefaultDataAdapter):
    """Load official graph operations and reproduce OpenAI's node-set grader."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.reformat_subset = True

    def record_to_sample(self, record: dict[str, Any]) -> Sample:
        """Preserve the published prompt and keep the node set as one structured target."""
        return Sample(
            input=record['prompt'],
            target=json.dumps(record['answer_nodes']),
            subset_key=record['problem_type'],
            metadata={'problem_type': record['problem_type'], 'prompt_chars': record['prompt_chars']},
        )

    def extract_answer(self, prediction: str, task_state: TaskState) -> str:
        """Return a JSON node list, or an empty string for a reference-parser failure."""
        # Keep the reference's literal last line and greedy regex, including their edge cases.
        line = prediction.split('\n')[-1]
        if 'Final Answer:' not in line:
            return ''
        list_part = re.search(r'\[.*\]', line)
        if list_part is None:
            return ''
        nodes = list_part.group(0).strip('[]').split(',')
        return json.dumps([node.strip() for node in nodes if node.strip()])

    def match_score(
        self, original_prediction: str, filtered_prediction: str, reference: str, task_state: TaskState
    ) -> Score:
        """Score node sets, distinguishing a parsed empty list from a parse failure."""
        failed_to_parse = filtered_prediction == ''
        sampled_set = set(json.loads(filtered_prediction)) if not failed_to_parse else set()
        truth_set = set(json.loads(reference))
        precision = recall = f1 = 0.0
        if not failed_to_parse:
            if not truth_set and not sampled_set:
                precision = recall = f1 = 1.0
            else:
                overlap = len(sampled_set & truth_set)
                recall = overlap / len(truth_set) if truth_set else 0.0
                precision = overlap / len(sampled_set) if sampled_set else 0.0
                f1 = 2 * (recall * precision) / (recall + precision) if recall + precision > 0 else 0.0
        return Score(
            value={'f1': f1, 'precision': precision, 'recall': recall},
            main_score_name='f1',
            prediction=original_prediction,
            extracted_prediction=filtered_prediction,
            metadata={'failed_to_parse': failed_to_parse},
        )
