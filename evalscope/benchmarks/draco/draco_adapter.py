import json
from collections.abc import Sequence
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict

from evalscope.api.agent import AgentLoopResult
from evalscope.api.benchmark import AgentLoopAdapter, BenchmarkMeta
from evalscope.api.dataset import Sample
from evalscope.api.judge import (
    CaseVerdict,
    JudgeCase,
    JudgeContext,
    JudgeDefinition,
    JudgeRequest,
    OutputContract,
    Placement,
    ReducedVerdict,
)
from evalscope.api.messages import ChatMessageSystem, ChatMessageUser
from evalscope.api.registry import register_benchmark
from evalscope.constants import ScoringPolicy, Tags

from .utils import SYSTEM_PROMPT

HF_DATASET_REVISION = 'ce076749809027649ebd331bcb70f42bf720d387'
MS_DATASET_REVISION = '70b096532524446da5e914694b0658a655131a33'

DOMAIN_SUBSETS = {
    'Academic': 'academic',
    'Finance': 'finance',
    'General Knowledge': 'general_knowledge',
    'Law': 'law',
    'Medicine': 'medicine',
    'Needle in a Haystack': 'needle_in_a_haystack',
    'Personalized Assistant': 'personalized_assistant',
    'Shopping/Product Comparison': 'shopping_product_comparison',
    'Technology': 'technology',
    'UX Design': 'ux_design',
}

DESCRIPTION = """
## Overview

DRACO (Deep Research Accuracy, Completeness, and Objectivity) evaluates systems that research open-ended questions and
write source-backed reports.

## Task Description

- **Task Type**: Single-turn deep research with expert-rubric grading
- **Input**: A natural-language research request
- **Output**: A research report with source citations where required
- **Domain**: Ten domains including finance, technology, law, and academic research

## Key Features

- The public English test split contains 100 tasks and 3,934 independently graded criteria. EvalScope reports one
  subset per domain.
- The rubrics cover factual accuracy, breadth and depth of analysis, presentation quality, and citation quality. A
  criterion can reward a desired feature or penalize an error.
- EvalScope loads the [ModelScope mirror](https://modelscope.cn/datasets/evalscope/DRACO/summary) by default. The
  [official dataset](https://huggingface.co/datasets/perplexity-ai/draco) is also available with `--dataset-hub huggingface`.

## Evaluation Notes

- The tested system receives the published query. A full run needs an agent with web search and fetch tools.
  If a native agent exhausts its step budget while still searching, it gets one final turn to write a report.
- The [paper](https://arxiv.org/html/2602.11685v1#S4.SS2) grades each criterion independently using `MET` or `UNMET`.
  `normalized_score` (primary) divides the sum of signed weights for MET criteria by the total positive weight and clips
  the per-task score to [0, 1]. `pass_rate` is the fraction of positive criteria marked MET or negative criteria marked
  UNMET. Both metrics are averaged over tasks and reported as ratios.
- Configure `judge.models` with the judge endpoint and model ID. The paper used Gemini 3 Pro as its primary judge and
  averaged five independent grading runs per response. Set `judge.repeats=5` and `judge.aggregation='mean'` for the same
  repeat protocol. Scores depend on the judge model and the tested agent's web configuration.
- The full split costs 3,934 LLM judge requests per judge and repeat. A run with an invalid or failed criterion verdict
  is excluded from scoring. Start with one subset and a small sample limit for a smoke test.

For a native smoke test, replace the agent configuration in the CLI example with the following option.
Use the URL of a Streamable HTTP MCP server that provides web search and fetch. In Python, pass the same
server in `NativeAgentConfig(mcp_servers=[...])`. The generic examples below use an agent without web tools.

```bash
--agent-config '{"mode":"native","strategy":"function_calling","max_steps":8,"mcp_servers":[{"type":"http","url":"https://YOUR_SEARCH_MCP/mcp"}]}'
```
""".strip()


class CriterionGrade(BaseModel):
    """The official JSON verdict for one criterion."""

    model_config = ConfigDict(extra='forbid')
    explanation: str
    criterion_status: Literal['MET', 'UNMET']


CRITERION_CONTRACT = OutputContract(schema_model=CriterionGrade)


@register_benchmark(
    BenchmarkMeta(
        name='draco',
        pretty_name='DRACO',
        dataset_id='evalscope/DRACO',
        dataset_revision=MS_DATASET_REVISION,
        hf_dataset_id='perplexity-ai/draco',
        hf_dataset_revision=HF_DATASET_REVISION,
        evaluation_version='v1.0',
        tags=[Tags.AGENT, Tags.KNOWLEDGE, Tags.RETRIEVAL],
        description=DESCRIPTION,
        paper_url='https://arxiv.org/abs/2602.11685',
        subset_list=list(DOMAIN_SUBSETS.values()),
        eval_split='test',
        few_shot_num=0,
        few_shot_mode='disabled',
        prompt_template='{question}',
        metric_list=['normalized_score', 'pass_rate'],
        primary_metric='normalized_score',
        aggregation='mean',
    )
)
class DracoAdapter(AgentLoopAdapter):
    """Evaluate research reports with DRACO's signed, per-criterion rubrics."""

    scoring_policy = ScoringPolicy.JUDGE_ONLY

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.reformat_subset = True

    def record_to_sample(self, record: dict[str, Any]) -> Sample:
        """Preserve the published query and rubric and group the task by domain."""
        return Sample(
            input=record['problem'],
            target=record['answer'],
            subset_key=DOMAIN_SUBSETS[record['domain']],
            metadata={'id': record['id'], 'domain': record['domain']},
        )

    def build_max_steps_finalization_message(self, sample: Sample) -> str:
        """Ask the agent to write its report from the research already gathered."""
        return (
            'The research step budget is exhausted. Write the final research report now using the available evidence. '
            'Include the relevant source citations.'
        )

    def should_finalize_after_max_steps(self, result: AgentLoopResult) -> bool:
        """Allow a final turn if the last output was a tool request or contained no report."""
        return bool(result.final_output.message.tool_calls) or super().should_finalize_after_max_steps(result)

    def judge_definition(self, context: JudgeContext) -> JudgeDefinition:
        """Declare one required judge case for each rubric criterion."""
        rubric = json.loads(context.reference)
        cases = [
            JudgeCase(case_id=criterion['id'], output_contract=CRITERION_CONTRACT, metadata=criterion)
            for section in rubric['sections']
            for criterion in section['criteria']
        ]
        if not any(case.metadata['weight'] > 0 for case in cases):
            raise ValueError(f'DRACO rubric {rubric["id"]!r} needs at least one positive weight.')
        return JudgeDefinition.workflow(
            cases=cases,
            request=self._judge_request,
            reduce=self._reduce_verdicts,
            main_score_name='normalized_score',
        )

    @staticmethod
    def _judge_request(
        case: JudgeCase, placement: Placement, completed: Sequence[CaseVerdict], context: JudgeContext
    ) -> JudgeRequest:
        criterion_type = 'negative' if case.metadata['weight'] < 0 else 'positive'
        query = context.task_state.input
        if isinstance(query, list):
            query = next(message.text for message in query if message.role == 'user')
        requirement = case.metadata['requirement']
        response = context.filtered_prediction
        user_prompt = (
            f'<criterion_type>\n{criterion_type}\n</criterion_type>\n\n'
            f'<criterion>\n{requirement}\n</criterion>\n\n'
            f'<query>{query}</query>\n\n'
            f'<response>\n{response}\n</response>'
        )
        return JudgeRequest(messages=[ChatMessageSystem(content=SYSTEM_PROMPT), ChatMessageUser(content=user_prompt)])

    @staticmethod
    def _reduce_verdicts(verdicts: Sequence[CaseVerdict], context: JudgeContext) -> ReducedVerdict:
        weights_and_verdicts = [(verdict.metadata['weight'], verdict.value.criterion_status) for verdict in verdicts]
        positive_weight = sum(weight for weight, _ in weights_and_verdicts if weight > 0)
        raw_weight = sum(weight for weight, status in weights_and_verdicts if status == 'MET')
        passes = sum(
            (weight > 0 and status == 'MET') or (weight < 0 and status == 'UNMET')
            for weight, status in weights_and_verdicts
        )
        return ReducedVerdict(
            value={
                'normalized_score': max(0.0, min(1.0, raw_weight / positive_weight)),
                'pass_rate': passes / len(verdicts),
            },
        )
