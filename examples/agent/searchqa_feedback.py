"""Compare MS-Agent SearchQA evaluation_results directories without a model or ms_agent import.

python examples/agent/searchqa_feedback.py dataset.json init/ last/ best/ \
    --environment readonly-index-v1 --verifier searchqa-a8c249d3

Use one frozen dataset, execution environment and scoring revision. Directory names identify
workflow versions. Each contains evaluation_results/<id>.json or the per-item JSON files directly.
"""

import argparse
import json
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

from pydantic import BaseModel, Field

from evalscope import TaskConfig
from evalscope.analysis import AgentTask, analyze_feedback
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
    score: float = Field(ge=0, le=1)
    f1_score: float | None = Field(default=None, ge=0, le=1)
    answers: list[str] | None = None


def convert(
    questions: list[Question], source: Path, root: Path, environment: str, verifier: str
) -> None:
    """Build disposable native reviews. Keep failures visible and separate from wrong answers."""
    folder = source / 'evaluation_results'
    files = {p.stem: p for p in (folder if folder.is_dir() else source).glob('*.json')}
    ids = {str(q.id) for q in questions}
    if not files or files.keys() - ids or len(ids) != len(questions):
        raise ValueError('Expected a nonempty set of results and unique IDs from the question list')
    config = TaskConfig(model='searchqa', eval_type='mock_llm', datasets=['searchqa'])
    specs = {'searchqa': ResolvedBenchmarkSpec(name='searchqa', dataset_id='local', metric_list=['em', 'f1'])}
    identity = build_evaluation_identity(specs, {'searchqa': 'v1.0'}, config)
    config.dump_yaml(str(root / 'configs'), build_generated_evaluation_metadata(specs, identity), strict=True)
    reviews = root / 'reviews' / 'searchqa'
    reviews.mkdir(parents=True)
    scores, f1s = [], []
    failed = 0
    with (reviews / 'searchqa_default.jsonl').open('w', encoding='utf-8') as out:
        for i, q in enumerate(questions):
            path = files.get(str(q.id))
            raw = Result.model_validate_json(path.read_bytes()) if path else None
            query = f'## Context\n{q.context}\n\n## Question\n{q.question}'
            task = AgentTask(case_id=str(q.id), context=query, scope='root', environment=environment,
                             verifier=verifier, version=source.name)
            if raw:
                if raw.score not in (0, 1):
                    raise ValueError('Expected binary EM')
                scores.append(raw.score)
                if raw.f1_score is not None:
                    f1s.append(raw.f1_score)
            if raw and raw.messages:
                if raw.answers != q.answers or raw.f1_score is None or not any(
                    m.get('role') == 'user' and m.get('content') == query for m in raw.messages
                ):
                    raise ValueError(f'Check question, references and F1 for item {q.id}')
                last = raw.messages[-1]
                answer = last.get('content') if last.get('role') == 'assistant' else None
                score = Score(value={'em': raw.score, 'f1': raw.f1_score}, prediction=answer)
            else:
                failed += int(raw is not None)
                score = Score(status=ScoreStatus.EXCLUDED, explanation='empty_rollout' if raw else 'missing_result')
            row = ReviewResult(
                index=i, messages=[ChatMessageUser(content=query)], target=q.answers,
                sample_score=SampleScore(sample_id=q.id, score=score, sample_metadata={'feedback_task': task.model_dump()}),
            )
            out.write(row.model_dump_json() + '\n')
    print(json.dumps(dict(version=source.name, saved=len(scores), em=mean(scores), f1_n=len(f1s),
                          f1=mean(f1s) if f1s else None, empty=failed, missing=len(ids)-len(files))))


def main() -> None:
    """Show source denominators first, then comparable task-level EM and F1."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', type=Path)
    parser.add_argument('runs', type=Path, nargs='+')
    parser.add_argument('--environment', required=True)
    parser.add_argument('--verifier', required=True)
    args = parser.parse_args()
    questions = [Question.model_validate(q) for q in json.loads(args.dataset.read_text(encoding='utf-8'))]
    if len({r.name for r in args.runs}) != len(args.runs) or len(args.runs) < 2:
        parser.error('Supply at least two uniquely named workflow directories')
    with TemporaryDirectory() as tmp:
        for i, source in enumerate(args.runs):
            convert(questions, source, Path(tmp) / str(i), args.environment, args.verifier)
        for i, source in enumerate(args.runs[1:], 1):
            report = analyze_feedback(Path(tmp) / str(i), baseline_dir=Path(tmp) / '0', task_mode=True)
            print(json.dumps({
                'baseline': args.runs[0].name, 'candidate': source.name,
                **{key: report.overall.metrics[key].model_dump() for key in ('task_success', 'f1')},
            }))


if __name__ == '__main__':
    main()
