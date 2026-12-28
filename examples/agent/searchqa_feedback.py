"""Compare MS-Agent SearchQA evaluation_results directories without a model or ms_agent import.

python examples/agent/searchqa_feedback.py dataset.json init/ last/ best/ \
    --output feedback --environment readonly-index-v1 --verifier searchqa-a8c249d3

Use one frozen dataset, execution environment and scoring revision. Directory names identify
workflow versions. Each contains evaluation_results/<id>.json or the per-item JSON files directly.
"""

import argparse
import json
from pathlib import Path
from statistics import mean
from typing import Literal

from pydantic import BaseModel, Field

from evalscope import TaskConfig
from evalscope.analysis import AgentTask, analyze_feedback
from evalscope.api.agent.trace import AgentTrace, AgentTraceEvent, EventType
from evalscope.api.evaluator.cache import ReviewResult
from evalscope.api.messages import ChatMessageUser
from evalscope.api.metric import SampleScore, Score
from evalscope.constants import ScoreStatus
from evalscope.evaluation_versioning import (
    ResolvedBenchmarkSpec,
    build_evaluation_identity,
    build_generated_evaluation_metadata,
)


class Question(BaseModel):
    """The original task list, independent of rollout order."""

    id: str | int
    question: str
    context: str
    answers: list[str] = Field(min_length=1)


class Result(BaseModel):
    """Persisted EM and token F1 are authoritative. Never rejudge the extracted prediction."""

    messages: list[dict]
    score: Literal[0, 1]
    f1_score: float | None = Field(default=None, ge=0, le=1)
    answers: list[str] | None = None


def _tokens(messages: list[dict]) -> int | None:
    # MS-Agent attaches per-request usage to assistant messages. Cached tokens are included in prompt_tokens.
    totals = {}
    for message in messages:
        if message.get('role') != 'assistant':
            continue
        records = message.get('usage_records')
        if not records or len(records) < (message.get('api_calls') or 1):
            return None
        for record in records:
            key, usage = record.get('record_id'), record.get('usage') or {}
            counts = [usage.get(k) for k in ('prompt_tokens', 'completion_tokens')]
            if not key or record.get('usage_status') != 'complete' or record.get('usage_available') is False:
                return None
            if any(type(v) is not int or v < 0 for v in counts):
                return None
            if totals.setdefault(key, sum(counts)) != sum(counts):
                return None
    return sum(totals.values()) if totals else None


def convert(
    questions: list[Question], source: Path, root: Path, environment: str, verifier: str
) -> None:
    """Import scores and selected evidence into a fresh output directory."""
    folder = source / 'evaluation_results'
    files = {p.stem: p for p in (folder if folder.is_dir() else source).glob('*.json')}
    ids = {str(q.id) for q in questions}
    if not files or files.keys() - ids or len(ids) != len(questions):
        raise ValueError('Expected a nonempty set of results and unique IDs from the question list')
    systems = set()
    reviews = root / 'reviews' / 'searchqa'
    reviews.mkdir(parents=True)
    scores, f1s = [], []
    failed = 0
    with (reviews / 'searchqa_default.jsonl').open('w', encoding='utf-8') as out:
        for i, q in enumerate(questions):
            path = files.get(str(q.id))
            raw = Result.model_validate_json(path.read_bytes()) if path else None
            query = f'## Context\n{q.context}\n\n## Question\n{q.question}'
            task = AgentTask(case_id=str(q.id), context='searchqa', scope='root', environment=environment,
                             verifier=verifier, version=source.name)
            if raw:
                scores.append(raw.score)
                if raw.f1_score is not None:
                    f1s.append(raw.f1_score)
            trace = None
            if raw and raw.messages:
                if raw.answers != q.answers or raw.f1_score is None or not any(
                    m.get('role') == 'user' and m.get('content') == query for m in raw.messages
                ):
                    raise ValueError(f'Check question, references and F1 for item {q.id}')
                # MS-Agent appends per-session transcript paths and the skill under test to the task prompt.
                marker = "\n## Your workspace and the framework's records"
                systems.add(tuple(m['content'].partition(marker)[0].rstrip() for m in raw.messages
                                  if m.get('role') == 'system'))
                last = raw.messages[-1]
                answer = last.get('content') if last.get('role') == 'assistant' else None
                events = [
                    AgentTraceEvent(step=position, timestamp=0, type=EventType.TOOL_CALL,
                                    payload={'id': c.get('id'), 'name': c.get('tool_name')})
                    for position, m in enumerate(raw.messages) for c in m.get('tool_calls') or []
                ]
                trace = AgentTrace(framework='ms-agent', events=events)
                count = len(events) if any('tool_calls' in m for m in raw.messages) else None
                score = Score(value={'em': raw.score, 'f1': raw.f1_score}, prediction=answer,
                              metadata={'historical_tokens': _tokens(raw.messages), 'tool_calls': count})
            else:
                failed += int(raw is not None)
                score = Score(status=ScoreStatus.EXCLUDED, explanation='empty_rollout' if raw else 'missing_result')
            row = ReviewResult(
                index=i, messages=[ChatMessageUser(id=str(q.id), content=query)], target=q.answers, agent_trace=trace,
                sample_score=SampleScore(
                    sample_id=q.id, score=score, sample_metadata={'feedback_task': task.model_dump()}
                ),
            )
            out.write(row.model_dump_json() + '\n')
    if len(systems) > 1:
        raise ValueError('Inconsistent system prompts in one SearchQA run')
    # This config describes offline import only. Never invoke the original model or repeat scoring.
    config = TaskConfig(model='searchqa', eval_type='mock_llm', datasets=['searchqa'])
    spec = ResolvedBenchmarkSpec(name='searchqa', dataset_id='local', metric_list=['em', 'f1'],
                                 system_prompt=json.dumps(next(iter(systems), ())))
    specs = {'searchqa': spec}
    identity = build_evaluation_identity(specs, {'searchqa': 'v1.0'}, config)
    config.dump_yaml(str(root / 'configs'), build_generated_evaluation_metadata(specs, identity), strict=True)
    print(json.dumps(dict(version=source.name, saved=len(scores), em=mean(scores), f1_n=len(f1s),
                          f1=mean(f1s) if f1s else None, empty=failed, missing=len(ids)-len(files))))


def main() -> None:
    """Show source denominators first, then comparable task-level EM and F1."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', type=Path)
    parser.add_argument('runs', type=Path, nargs='+')
    parser.add_argument('--output', type=Path, required=True, help='New directory for reusable reviews.')
    parser.add_argument('--environment', required=True)
    parser.add_argument('--verifier', required=True)
    args = parser.parse_args()
    questions = [Question.model_validate(q) for q in json.loads(args.dataset.read_text(encoding='utf-8'))]
    if len({r.name for r in args.runs}) != len(args.runs) or len(args.runs) < 2:
        parser.error('Supply at least two uniquely named workflow directories')
    args.output.mkdir(mode=0o700, parents=True)
    for source in args.runs:
        convert(questions, source, args.output / source.name, args.environment, args.verifier)
    base = args.runs[0].name
    for source in args.runs[1:]:
        report = analyze_feedback(args.output / source.name, baseline_dir=args.output / base, task_mode=True)
        metrics = ('task_success', 'f1', 'historical_tokens', 'tool_calls')
        print(json.dumps({
            'baseline': base, 'candidate': source.name,
            **{k: report.overall.metrics[k].model_dump() for k in metrics},
        }))


if __name__ == '__main__':
    main()
