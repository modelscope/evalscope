# flake8: noqa: E501
from typing import Any, Dict, List

from evalscope.api.benchmark import BenchmarkMeta, VisionLanguageAdapter
from evalscope.api.dataset import Sample
from evalscope.api.messages import ChatMessageUser, Content, ContentImage, ContentText
from evalscope.api.registry import register_benchmark
from evalscope.constants import ScoringPolicy, Tags
from evalscope.utils.logger import get_logger

logger = get_logger()

# 定义提示模板
PROMPT_TEMPLATE = """{question}
\n\n\nLet's think step by step and give the final answer in curly braces,
like this: {{final answer}}"
"""

SUBSET_LIST = ['default']


@register_benchmark(
    BenchmarkMeta(
        name='zerobench',
        pretty_name='ZeroBench',
        dataset_id='evalscope/zerobench',
        tags=[Tags.KNOWLEDGE, Tags.QA, Tags.MULTI_MODAL],
        description="""
## Overview

ZeroBench is a challenging visual reasoning benchmark for Large Multimodal Models (LMMs). It consists of 100 high-quality, manually curated questions covering numerous domains, reasoning types, and image types designed to be beyond current model capabilities.

## Task Description

- **Task Type**: Advanced Visual Reasoning
- **Input**: One or more images + challenging visual reasoning question
- **Output**: Step-by-step reasoning with final answer in curly braces
- **Domains**: Visual reasoning, perception, multi-step inference

## Key Features

- 100 manually curated high-quality questions
- Designed to challenge frontier models (zero pass@1 with greedy decoding)
- Covers diverse domains, reasoning types, and image types
- No model achieves 5/5 reliability score
- Tests limits of current visual reasoning capabilities

## Evaluation Notes

- Default evaluation uses the **zerobench** split
- Primary metric: **Accuracy** with LLM judge
- Answers must be in format: `{final answer}`
- Includes subquestions split for detailed analysis
- Uses image compression to handle large images
""",
        subset_list=SUBSET_LIST,
        metric_list=['acc'],
        eval_split='zerobench',
        few_shot_mode='disabled',
        train_split='zerobench_subquestions',
        prompt_template=PROMPT_TEMPLATE,
        max_image_bytes=10_000_000,
        evaluation_version='v1.1',
    )
)
class ZeroBenchAdapter(VisionLanguageAdapter):
    scoring_policy = ScoringPolicy.JUDGE_ONLY

    def record_to_sample(self, record: Dict[str, Any]) -> Sample:
        question = record['question_text']
        content_list: List[Content] = [ContentText(text=self.prompt_template.format(question=question))]
        for img in record['question_images_decoded']:
            image_base64 = self._image_bytes_to_base64(img['bytes'], guess_mimetype=True)
            content_list.append(ContentImage(image=image_base64))

        metadata = {
            'question_id': record['question_id'],
            'question_images': record['question_images'],
            'image_attribution': record['image_attribution'],
        }

        return Sample(
            input=[ChatMessageUser(content=content_list)], target=record['question_answer'], metadata=metadata
        )
