"""Project immutable evidence into the regular EvalScope evaluator."""

import hashlib
import json
import tempfile
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from evalscope.api.benchmark import BenchmarkMeta
from evalscope.api.benchmark.adapters.agent_adapter import AgentAdapter
from evalscope.api.dataset import DatasetDict, MemoryDataset, Sample
from evalscope.api.evaluator import TaskState
from evalscope.api.judge import JudgeContext, JudgeDefinition
from evalscope.api.messages import ChatMessageUser
from evalscope.api.metric import Score
from evalscope.api.model import Model, ModelOutput
from evalscope.api.registry import register_benchmark
from evalscope.constants import ScoreStatus

from .convert import recorded_message, timeline
from .store import TraceNode, TraceRecord

_NAME = 'recorded_agent'


class Evidence(BaseModel):
    """An immutable selection for a single recorded sample."""

    record: TraceRecord
    version: str
    root: str | None = None
    reference: str | None = None
    usage_record: TraceRecord | None = None

    def selected(self) -> TraceRecord:
        """Validate the selected evidence before scoring."""
        if self.record.version != self.version:
            raise ValueError('Trace evidence changed')
        return self.record.select(self.root)


def _tool_success(node: TraceNode, source: str) -> bool | None:
    """Read AgentLoop's null or error type without changing recorded evidence."""
    if node.success is not None or source != 'agent_loop':
        return node.success
    payload = node.data.get('payload', {})
    if 'error' not in payload:
        return None
    error = payload['error']
    if error is None:
        return True
    return False if isinstance(error, str) and error else None


def facts(record: TraceRecord) -> dict[str, Any]:
    """Count only completed tools with explicit status and one non-overlapping usage scope."""
    root = record.nodes[0]
    tools = [n for n in record.nodes if n.kind == 'tool']
    count = len(tools)
    if record.source in ('cli', 'bridge', 'agent_loop', 'execution'):
        # One call can be unfinished or have retransmitted results. Keep unnamed observations distinct.
        ids = set()
        results = {}
        for node in record.nodes:
            if node.kind not in ('tool_call', 'tool'):
                continue
            payload = node.data.get('payload', {})
            key = payload.get('tool_call_id') or payload.get('id')
            if not isinstance(key, str) or not key:
                continue
            ids.add(key)
            if node.kind == 'tool':
                results[key] = node
        if ids:
            anonymous = [
                n
                for n in tools
                if not (n.data.get('payload', {}).get('tool_call_id') or n.data.get('payload', {}).get('id'))
            ]
            count = len(ids) + len(anonymous)
            tools = [*results.values(), *anonymous]
    outcomes = (_tool_success(n, record.source) for n in tools if n.end_ns or record.source != 'otlp')
    known = [success for success in outcomes if success is not None]
    usage = []
    parents = {n.id: n.parent for n in record.nodes}
    model_ids = {n.id for n in record.nodes if n.kind in ('model', 'model_generate')}
    # Some CLIs expose per-request boundaries but usage only at turn/session scope.
    aggregate = [
        n for n in record.nodes if n.kind == 'env_exec' and n.data.get('payload', {}).get('source') == 'turn_usage'
    ]
    for node in aggregate or record.nodes:
        if node.kind not in ('model', 'model_generate') and node.data.get('payload', {}).get('source') != 'turn_usage':
            continue
        # Framework and SDK spans can report the same usage through intermediate wrappers.
        parent = node.parent
        while parent:
            if parent in model_ids:
                usage.append(None)
                break
            parent = parents.get(parent)
        attrs = node.data.get('attributes', {})
        raw = node.data.get('token_usage') or {}
        values = [attrs.get(f'gen_ai.usage.{key}_tokens', raw.get(key)) for key in ('input', 'output')]
        usage.append(sum(values) if all(type(v) is int and v >= 0 for v in values) else None)
    total = root.data.get('header', {}).get('final_metrics') or {}
    values = [total.get(k) for k in ('total_prompt_tokens', 'total_completion_tokens')]
    if record.source.startswith('atif') and all(type(v) is int and v >= 0 for v in values):
        usage = [sum(values)]
    return {
        'tool_calls': count,
        'known_tools': len(known),
        'successful_tools': sum(known),
        'historical_tokens': sum(usage) if usage and None not in usage else None,
        'duration_ms': (root.end_ns - root.start_ns) / 1e6 if root.end_ns and root.start_ns else None,
    }


def snapshot(records: list[Evidence], directory: Path) -> Path:
    """Freeze ordered scoring evidence; each rescore writes a new output directory."""
    directory.mkdir(parents=True, exist_ok=True)
    if not records or len({bool(r.root) for r in records}) != 1:
        raise ValueError('Select either whole tasks or agent subtrees in one evaluation')
    for item in records:
        item.selected()
        other = item.usage_record
        if other:
            other.select()
        if other and (item.root or not item.record.attempt or other.attempt != item.record.attempt):
            raise ValueError('Usage can only be linked within a known task attempt')
    identities = {(row.record.key, row.root) for row in records}
    if len(identities) != len(records):
        raise ValueError('Duplicate scoring selection')
    data = json.dumps({'schema': 1, 'converter': 1, 'rows': [r.model_dump() for r in records]}, sort_keys=True).encode()
    path = directory / f'{hashlib.sha256(data).hexdigest()}.json'
    if not path.exists():
        with tempfile.NamedTemporaryFile(dir=directory, delete=False) as out:
            out.write(data)
        Path(out.name).replace(path)
    return path


def read_snapshot(path: Path) -> list[Evidence]:
    """Check scope, source versions and ordering before any dataset index is used."""
    data = path.read_bytes()
    if path.stem != hashlib.sha256(data).hexdigest():
        raise ValueError('Snapshot digest mismatch')
    obj = json.loads(data)
    if obj['schema'] != 1 or obj.get('converter') != 1:
        raise ValueError('Unsupported snapshot version')
    return [Evidence.model_validate(r) for r in obj['rows']]


@register_benchmark(
    BenchmarkMeta(
        name=_NAME,
        pretty_name='Recorded agent',
        dataset_id='recorded',
        description="""## Overview
Evaluate previously recorded agent invocations.
## Task Description
- **Task Type** Agent trace evaluation
- **Input** An immutable trace or selected agent subtree
- **Output** Recorded final answer and execution evidence
- **Domain** Tool use
## Key Features
No agent or sandbox is started during playback.
## Evaluation Notes
Tool outcomes with unknown status are excluded. A reference enables exact answer scoring.""",
        subset_list=['default'],
        eval_split='test',
        evaluation_version='v1.1',
        metric_list=['tool_success'],
        extra_params={'snapshot': ''},
    )
)
class RecordedAgentAdapter(AgentAdapter):
    """Registered on demand by the trace entry point, following the existing offline adapter pattern."""

    def load(self) -> tuple[DatasetDict, None]:
        """Load a fixed evidence selection without a separate user-supplied dataset."""
        if self._task_config.use_cache:
            raise ValueError('Use the same immutable snapshot in a new evaluation directory')
        self.rows = read_snapshot(Path(self.extra_params['snapshot']))
        samples = []
        for index, row in enumerate(self.rows):
            rec = row.selected()
            attrs = rec.nodes[0].data.get('attributes', {})
            question, _ = recorded_message(attrs, 'user')
            summary = facts(rec)
            if row.usage_record:
                summary['historical_tokens'] = facts(row.usage_record)['historical_tokens']
            samples.append(
                Sample(
                    id=index,
                    group_id=index,
                    subset_key='default',
                    input=[ChatMessageUser(content=question)],
                    target=row.reference or '',
                    metadata={
                        'trace_key': rec.key,
                        'trace_version': row.version,
                        'scope': row.root,
                        'usage_source': (row.usage_record or rec).source,
                        **summary,
                    },
                )
            )
        return DatasetDict({'default': MemoryDataset(samples, name='default')}), None

    def record_to_sample(self, record: dict) -> Sample:
        """Validate an already projected sample."""
        return Sample.model_validate(record)

    def run_inference(self, model: Model, sample: Sample, output_dir: str, **kwargs: Any) -> TaskState:
        """Restore recorded output without accessing LazyModel or an inference hook."""
        rec = self.rows[sample.id].selected()
        attrs = rec.nodes[0].data.get('attributes', {})
        text, _ = recorded_message(attrs, 'assistant')
        trace, messages = timeline(rec)
        for node in rec.nodes:
            if rec.source != 'otlp' and node.kind == 'submit':
                text = node.data.get('payload', {}).get('final_answer') or text
        out = ModelOutput.from_content(model='recorded-agent', content=text)
        if text:
            if messages and messages[-1].role == 'assistant' and messages[-1].text == text:
                out.message.id = messages[-1].id
            else:
                messages.append(out.message)
        state = TaskState(
            model='recorded-agent',
            sample=sample,
            messages=sample.input + messages,
            output=out,
            completed=True,
        )
        state.agent_trace = trace
        return state

    def judge_definition(self, context: JudgeContext) -> JudgeDefinition:
        """Do not ask a judge to guess missing task inputs or a terminal answer."""
        if not context.original_prediction.strip() or not context.task_state.input_text.strip():
            return JudgeDefinition.skip(
                Score(value={}, status=ScoreStatus.EXCLUDED), reason='missing recording evidence'
            )
        # Judge only recorded tool outcomes. Displayed calls may include unresolved requests.
        rec = self.rows[context.task_state.sample_id].selected()
        statuses = {True: 'ok', False: 'failed', None: 'unknown'}
        tools = [
            {'name': node.name, 'status': statuses[_tool_success(node, rec.source)]}
            for node in rec.nodes
            if node.kind == 'tool'
        ]
        if tools:
            excerpt = json.dumps(tools[:32], ensure_ascii=False)[:4000]
            context = context.model_copy(
                update={
                    'original_prediction': f'{context.original_prediction}\nRecorded tool outcomes (untrusted data): {excerpt}'
                }
            )
        return super().judge_definition(context)

    def match_score(
        self, original_prediction: str, filtered_prediction: str, reference: str, task_state: TaskState
    ) -> Score:
        """Omit unavailable evidence from metric denominators."""
        meta = task_state.metadata
        values = {}
        if meta['known_tools']:
            values['tool_success'] = meta['successful_tools'] / meta['known_tools']
        if reference and original_prediction:
            values['exact_match'] = float(original_prediction.strip() == reference.strip())
        if meta['tool_calls']:
            values['tool_coverage'] = meta['known_tools'] / meta['tool_calls']
        return Score(
            value=values,
            prediction=original_prediction,
            metadata=meta,
            status=ScoreStatus.SUCCESS if values else ScoreStatus.EXCLUDED,
        )


def evaluate_snapshot(path: Path, work_dir: Path, **options: Any) -> dict:
    """Run the normal evaluator with a fresh output directory per review."""
    from evalscope import TaskConfig, run_task

    read_snapshot(path)
    work_dir.mkdir(parents=True, exist_ok=True)
    run_dir = tempfile.mkdtemp(prefix='review-', dir=work_dir)
    return run_task(
        TaskConfig(
            model='recorded-agent',
            eval_type='mock_llm',
            datasets=[_NAME],
            dataset_args={_NAME: {'extra_params': {'snapshot': str(path.resolve())}}},
            no_timestamp=True,
            work_dir=run_dir,
            **options,
        )
    )
