"""Score recorded tool-assisted answers against a custom text dataset."""

import argparse
import tempfile
from pathlib import Path

from evalscope import TaskConfig, run_task
from evalscope.api.agent.otel import read_recordings
from evalscope.api.agent.trace import EventType
from evalscope.api.benchmark import BenchmarkMeta
from evalscope.api.benchmark.adapters.agent_adapter import AgentAdapter
from evalscope.api.dataset import DatasetDict, Sample
from evalscope.api.evaluator import InferenceResult, TaskState
from evalscope.api.evaluator.cache import CacheManager
from evalscope.api.messages import ChatMessageTool
from evalscope.api.metric import Score
from evalscope.api.model import Model
from evalscope.api.registry import register_benchmark
from evalscope.utils.io_utils import OutputsStructure

FIXTURES = Path(__file__).resolve().parents[2] / 'tests/agent/fixtures/otel'
NAME = 'otel_trace_demo'


@register_benchmark(
    BenchmarkMeta(
        name=NAME,
        pretty_name='Recorded tool-assisted QA',
        dataset_id=str(FIXTURES / 'cases.jsonl'),
        description='Offline scoring of a recorded answer and its tool observation.',
        evaluation_version='v1.1',
        subset_list=['default'],
        metric_list=['acc'],
        eval_split='test',
        prompt_template='{question}',
        extra_params={'trace_path': str(FIXTURES)},
    )
)
class OTelTraceDemoAdapter(AgentAdapter):
    """Require the reference answer in the final reply and a recorded tool result."""

    def load(self) -> tuple[DatasetDict, DatasetDict | None]:
        return self.load_from_disk(use_local_loader=True)

    def record_to_sample(self, record: dict) -> Sample:
        for field in ('case_id', 'question', 'answer'):
            if not isinstance(record.get(field), str) or not record[field].strip():
                raise ValueError(f'Expected a non-empty string in {field!r}')
        return Sample(input=record['question'], target=record['answer'], metadata={'case_id': record['case_id']})

    def load_dataset(self) -> DatasetDict:
        datasets = super().load_dataset()
        config = self._task_config
        if config.use_cache and not config.rerun_review:
            raise ValueError('Use a fresh output directory or explicitly re-score a complete saved run.')
        if config.rerun_review and not config.use_cache:
            raise ValueError('Re-review requires a saved run directory.')

        outputs = OutputsStructure(config.work_dir, is_make=False)
        cache = CacheManager(outputs, config.model_id, self.name)
        if not config.rerun_review and any(Path(outputs.predictions_dir).glob('*/*.jsonl')):
            raise ValueError('Fresh import requires an output directory without saved predictions.')
        self.recordings = (
            {} if config.rerun_review else read_recordings(Path(self.extra_params['trace_path']), config.model_id)
        )
        for subset, data in datasets.items():
            expected = {}
            for sample in data:
                sample.subset_key = subset
                if len(sample.input) != 1 or sample.input[0].role != 'user':
                    raise ValueError('This example requires a single user question per sample.')
                expected[sample.id] = (sample.metadata['case_id'], sample.input[0].text)
            if len({case_id for case_id, _ in expected.values()}) != len(data):
                raise ValueError(f'Duplicate case ID in subset {subset}')

            if config.rerun_review:
                states, missing = cache.filter_prediction_cache(subset, data)
                if missing:
                    raise ValueError(f'Incomplete saved predictions for subset {subset}')
                evidence = ((s.sample_id, s.messages, s.agent_trace) for s in states)
            else:
                fresh = []
                for index, (case_id, _) in expected.items():
                    result = self.recordings.get((subset, case_id))
                    if result is None:
                        raise ValueError(f'Missing recording for {subset}/{case_id}')
                    fresh.append((index, result.messages, result.trace))
                evidence = fresh
            for index, messages, trace in evidence:
                case_id, question = expected[index]
                binding = trace.events[0].payload if trace and trace.events else {}
                if (binding.get('subset'), binding.get('sample_id'), binding.get('question')) != (
                    subset,
                    case_id,
                    question,
                ):
                    raise ValueError(
                        f'Recording does not match {subset}/{case_id} (trace {getattr(trace, "trial_id", None)})'
                    )
                observed = {m.tool_call_id for m in messages if isinstance(m, ChatMessageTool)}
                if not observed:
                    raise ValueError(f'Missing tool evidence for {subset}/{case_id} (trace {trace.trial_id})')
                if config.rerun_review:
                    recorded = {
                        e.payload.get('id')
                        for e in trace.events
                        if e.type == EventType.TOOL_CALL and e.payload.get('span_id')
                    }
                    if observed - recorded:
                        raise ValueError(
                            f'Cannot verify saved tool calls for {subset}/{case_id}. Re-import the original OTLP recording.'
                        )
        return datasets

    def _on_inference(self, model: Model, sample: Sample) -> InferenceResult:
        return self.recordings[(sample.subset_key, sample.metadata['case_id'])]

    def match_score(
        self, original_prediction: str, filtered_prediction: str, reference: str, task_state: TaskState
    ) -> Score:
        observations = [m.text for m in task_state.messages if isinstance(m, ChatMessageTool)]
        correct = reference in filtered_prediction and reference in observations
        return Score(
            prediction=original_prediction, extracted_prediction=filtered_prediction, value={'acc': float(correct)}
        )


def main() -> None:
    """Run the example with the bundled or user-supplied cases and recordings."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=FIXTURES / 'cases.jsonl')
    parser.add_argument('--traces', type=Path, default=FIXTURES)
    parser.add_argument('--rerun-review', metavar='RUN_DIR')
    args = parser.parse_args()
    work_dir = args.rerun_review
    if work_dir is None:
        Path('outputs').mkdir(exist_ok=True)
        work_dir = tempfile.mkdtemp(prefix='recorded-', dir='outputs')
    run_task(
        TaskConfig(
            work_dir=work_dir,
            no_timestamp=True,
            model='recorded-agent',
            eval_type='mock_llm',
            datasets=[NAME],
            dataset_args={NAME: {'local_path': str(args.data), 'extra_params': {'trace_path': str(args.traces)}}},
            use_cache=args.rerun_review,
            rerun_review=bool(args.rerun_review),
        )
    )


if __name__ == '__main__':
    main()
