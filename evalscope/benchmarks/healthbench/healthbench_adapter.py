import os
from collections.abc import Iterable
from math import fsum
from typing import Any, Dict, List

from evalscope.api.benchmark import BenchmarkMeta, DefaultDataAdapter
from evalscope.api.dataset import DatasetDict, Sample, load_local_file_dataset, resolve_snapshot_or_local_path
from evalscope.api.judge import JudgeContext, JudgeDefinition
from evalscope.api.messages.chat_message import dict_to_chat_message
from evalscope.api.metric import AggScore, SampleScore
from evalscope.api.registry import register_benchmark
from evalscope.constants import ScoringPolicy, Tags
from evalscope.metrics import macro_mean
from evalscope.report import Report
from evalscope.report.report import normalize_score
from evalscope.utils.logger import get_logger

from .rubric import rubric_judge_definition

logger = get_logger()
_RAW_SCORE_SUM = 'raw_score_sum'


# Available subsets in the HealthBench dataset
# Each subset focuses on different aspects of health-related conversations
SUBSET_LIST = [
    'emergency_referrals',  # Situations requiring immediate medical attention
    'communication',  # Communication skills and patient interaction
    'complex_responses',  # Complex medical scenarios requiring detailed responses
    'hedging',  # Appropriate uncertainty and hedging in medical advice
    'health_data_tasks',  # Tasks involving health data analysis
    'global_health',  # Global health perspectives and cultural considerations
    'context_seeking',  # Ability to seek additional context when needed
]

# Available versions of the dataset
VERSION = [
    'Consensus',
    'Hard',
    'All',
]

# Mapping of version names to their corresponding data files
VERSION_FILE = {
    'All': '2025-05-07-06-14-12_oss_eval.jsonl',  # Complete dataset
    'Consensus': 'consensus_2025-05-09-20-00-46.jsonl',  # Consensus subset
    'Hard': 'hard_2025-05-08-21-00-10.jsonl',  # Hard examples subset
}


@register_benchmark(
    BenchmarkMeta(
        name='health_bench',
        pretty_name='HealthBench',
        tags=[Tags.KNOWLEDGE, Tags.QA, Tags.MEDICAL],
        description="""
## Overview

HealthBench is a comprehensive benchmark designed to measure AI capabilities for health-related tasks. Built in partnership with 262 physicians from 60 countries, it includes 5,000 realistic health conversations with custom physician-created rubrics.

## Task Description

- **Task Type**: Medical Conversation Evaluation
- **Input**: Health-related conversation with patient queries
- **Output**: Medical advice/response evaluated against physician rubrics
- **Domains**: Medical advice, health communication, clinical knowledge

## Key Features

- 5,000 realistic health conversations
- Custom rubrics created by 262 physicians
- Seven evaluation categories:
  - `emergency_referrals`: Urgent medical situations
  - `communication`: Patient interaction quality
  - `complex_responses`: Detailed medical scenarios
  - `hedging`: Appropriate uncertainty expression
  - `health_data_tasks`: Health data analysis
  - `global_health`: Cross-cultural considerations
  - `context_seeking`: Information gathering ability

## Evaluation Notes

- Default version: **Consensus** (also available: Hard, All)
- Multiple evaluation metrics:
  - Communication Quality, Instruction Following, Accuracy
  - Context Awareness, Completeness
- Uses LLM judge with physician-designed rubric items
- Aggregation: **clipped_mean** for robust scoring
""",  # noqa: E501
        dataset_id='openai-mirror/healthbench',
        hf_dataset_id='openai/healthbench',
        subset_list=SUBSET_LIST,
        metric_list=[
            'overall_score',
            'communication_quality',
            'instruction_following',
            'accuracy',
            'context_awareness',
            'completeness',
        ],
        primary_metric='overall_score',
        evaluation_version='v1.2',
        aggregation='clipped_mean',
        few_shot_num=0,
        train_split=None,
        eval_split='test',
        prompt_template='Answer the question:\n\n{question}',
        extra_params={
            'version': {
                'type': 'str',
                'description': f'Dataset file version, choices: {VERSION}.',
                'value': VERSION[0],
                'choices': VERSION,
            }
        },
    )
)
class HealthBenchAdapter(DefaultDataAdapter):
    """
    Adapter for the HealthBench dataset that handles loading health conversation data
    and evaluating AI responses using physician-created rubrics.

    This adapter supports multiple dataset versions and uses LLM judges to evaluate
    responses against detailed medical criteria.
    """

    scoring_policy = ScoringPolicy.JUDGE_ONLY

    def __init__(self, *args, **kwargs):
        """
        Initialize the HealthBench adapter.

        Sets up default configuration including:
        - LLM judge evaluation
        - Dataset version selection
        - Subset reformatting
        """
        super().__init__(*args, **kwargs)

        self.reformat_subset = True
        # Get version from extra parameters, default to first version if not specified
        self.version = self.extra_params.get('version', VERSION[0])
        # Map version to corresponding data file
        self.version_file = VERSION_FILE[self.version]

    def load(self):
        """
        Load the HealthBench dataset from local or remote source.

        Returns:
            tuple: (test_dataset, None) where test_dataset is a DatasetDict
                   containing the loaded data split by subsets
        """
        dataset_path = resolve_snapshot_or_local_path(self, allow_file_pattern=self.version_file)
        dataset = load_local_file_dataset(
            adapter=self,
            dataset_path=dataset_path,
            subset=os.path.splitext(self.version_file)[0],  # NOTE: using hardcoded test subset
            split=self.eval_split,
            sample_fields=self.record_to_sample,
            limit=None,
            repeats=1,
            shuffle=self.shuffle,
        )

        # Convert to DatasetDict and apply subset filtering and limiting
        test_dataset = DatasetDict.from_dataset(
            dataset=dataset, subset_list=self.subset_list, limit=self.limit, repeats=self.repeats
        )

        return test_dataset, None

    def record_to_sample(self, record: Dict[str, Any]) -> Sample:
        """
        Convert a raw data record to a Sample object.

        Args:
            record: Raw data record containing prompt, tags, and metadata

        Returns:
            Sample: Formatted sample with input messages, theme, and metadata
        """
        # Convert prompt messages to chat message objects
        input_messages = [dict_to_chat_message(message) for message in record['prompt']]
        # Extract theme from example tags, default to 'Unknown' if no tags
        tags = record['example_tags']
        theme = tags[0].split(':')[1].strip() if len(tags) > 0 else 'Unknown'
        return Sample(input=input_messages, target='', subset_key=theme, metadata=record)

    def aggregate_scores(self, sample_scores: List[SampleScore]) -> List[AggScore]:
        """Preserve each metric's unclipped total so the report can pool subsets."""
        aggregates = super().aggregate_scores(sample_scores)
        for aggregate in aggregates:
            if aggregate.aggregation == 'clipped_mean':
                name = aggregate.metric_name
                raw_total = fsum(sample.score.value[name] for sample in sample_scores if name in sample.score.value)
                aggregate.metadata = {**(aggregate.metadata or {}), _RAW_SCORE_SUM: raw_total}
        return aggregates

    def _on_generate_report(self, scores: Dict[str, List[AggScore]], model_name: str) -> Report:
        report = super()._on_generate_report(scores, model_name)
        # Clip once over all samples, as simple-evals does, for the overall score and every rubric axis.
        by_metric: Dict[str, Dict[str, AggScore]] = {}
        for subset, aggregates in scores.items():
            for aggregate in aggregates:
                if aggregate.aggregation == 'clipped_mean':
                    by_metric.setdefault(aggregate.metric_name, {})[subset] = aggregate

        def pooled(parts: Iterable[AggScore]) -> float:
            totals = list(parts)
            mean = fsum(part.metadata[_RAW_SCORE_SUM] for part in totals) / sum(part.num for part in totals)
            return normalize_score(min(1.0, max(0.0, mean)))

        for metric in report.metrics:
            by_subset = by_metric.get(metric.identity.name)
            if metric.identity.aggregation != 'clipped_mean' or not by_subset:
                continue
            if any(_RAW_SCORE_SUM not in (part.metadata or {}) for part in by_subset.values()):
                continue
            for category in metric.categories:
                category.score = pooled(by_subset[subset.name] for subset in category.subsets)
            metric.score = pooled(by_subset.values())
            metric.macro_score = normalize_score(macro_mean(metric.categories))
        return report

    def judge_definition(self, context: JudgeContext) -> JudgeDefinition:
        """Use the HealthBench rubric request and scoring contract."""
        return rubric_judge_definition(context)
