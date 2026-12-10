# Copyright (c) Alibaba, Inc. and its affiliates.
"""GenEval 2 Soft-TIFA scoring, dataset loading and full-pipeline regressions.

The official evaluator is mirrored by the pure scoring core in
``evalscope/metrics/vision/soft_tifa_scoring.py`` and the scripted judge in the
pipeline test; no real VQA model or paid API is involved.
"""
import base64
import json
import threading
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from evalscope.api.evaluator import TaskState
from evalscope.api.metric import Score, SingletonMetric
from evalscope.api.registry import get_benchmark
from evalscope.config import TaskConfig
from evalscope.constants import EvalType, FileConstants, ModelTask, ScoreStatus
from evalscope.metrics.vision.soft_tifa_scoring import (
    answer_variants,
    prompt_score,
    return_numeric_string,
    skill_counts,
)
from evalscope.run import run_task

FIXTURES = Path(__file__).parent / 'fixtures' / 'geneval2'


@pytest.fixture(autouse=True)
def isolated_metric_cache(monkeypatch):
    monkeypatch.setattr(SingletonMetric, '_instances', {})


class TestSoftTifaScoringCore:
    """The pure scoring core must reproduce the official evaluator behavior."""

    def test_numeric_string(self):
        assert return_numeric_string('seven') == '7'
        assert return_numeric_string('one') == '1'
        assert return_numeric_string('unknown-word') == 'other'

    def test_count_answer_variants(self):
        variants = answer_variants('How many toys are in the image?', 'two')
        assert variants == ['two', 'Two', ' two', ' Two', '2', ' 2']

    def test_yes_answer_variants(self):
        assert answer_variants('Is the backpack green?', 'Yes') == ['Yes', 'yes', ' yes', ' Yes']
        assert answer_variants('Are there any pigs in the image?', 'Yes') == ['Yes', 'yes', ' yes', ' Yes']

    def test_prompt_score_gm_matches_official_gmean(self):
        # scipy.stats.gmean([0.9, 0.5, 1.0]) reference value.
        assert prompt_score([0.9, 0.5, 1.0], 'gm') == pytest.approx(0.9 ** (1 / 3) * 0.5 ** (1 / 3), abs=1e-12)
        assert prompt_score([1.0, 1.0], 'gm') == 1.0
        assert prompt_score([0.9, 0.0], 'gm') == 0.0

    def test_prompt_score_am(self):
        assert prompt_score([0.9, 0.5], 'am') == pytest.approx(0.7)
        assert prompt_score([], 'gm') == 0.0

    def test_prompt_score_unknown_aggregation(self):
        with pytest.raises(ValueError, match='aggregation'):
            prompt_score([1.0], 'max')

    def test_skill_counts_pool_probabilities(self):
        counts = skill_counts(['count', 'object', 'count'], [0.8, 1.0, 0.4])
        assert counts['count'] == {'numerator': pytest.approx(1.2), 'denominator': 2}
        assert counts['object'] == {'numerator': pytest.approx(1.0), 'denominator': 1}


class TestGeneval2Adapter:
    def test_record_to_sample_preserves_atomic_metadata(self):
        adapter = get_benchmark('geneval2')
        record = {
            'prompt': 'a green backpack and a pig',
            'atom_count': 3,
            'vqa_list': [['How many pigs are in the image?', 'one'], ['Are there any pigs in the image?', 'Yes']],
            'skills': ['count', 'object'],
        }
        sample = adapter.record_to_sample(record)
        assert sample.input[0].content == 'a green backpack and a pig'
        assert sample.metadata['vqa_list'] == record['vqa_list']
        assert sample.metadata['skills'] == record['skills']
        assert sample.metadata['atom_count'] == 3

    def test_local_official_jsonl_dataset(self):
        adapter = get_benchmark('geneval2', TaskConfig(
            model='test', eval_type='mock_llm',
            dataset_args={'geneval2': {'dataset_id': str(FIXTURES / 'geneval2_data.jsonl')}}))
        data = adapter.load_dataset()['default']
        assert len(data) == 4
        assert data[0].metadata['skills'][0] == 'count'
        assert data[0].input[0].content == 'a green backpack and a pig'

    def test_convert_geneval2_jsonl_skips_blank_lines(self, tmp_path: Path):
        import evalscope.benchmarks.text2image.geneval2_adapter as module

        path = tmp_path / 'data.jsonl'
        path.write_text(json.dumps({'prompt': 'p', 'vqa_list': [['q?', 'Yes']], 'skills': ['object']}) + '\n\n')
        records = module.convert_geneval2_jsonl(str(path))
        assert len(records) == 1 and records[0]['atom_count'] is None


_PNG_1PX = base64.b64decode(
    'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII='
)


class _ImageHandler(BaseHTTPRequestHandler):

    def do_POST(self):
        self.rfile.read(int(self.headers.get('Content-Length', '0')))
        body = json.dumps({'created': 1, 'data': [{'b64_json': base64.b64encode(_PNG_1PX).decode()}]}).encode()
        self.send_response(200)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


@contextmanager
def _api_service(handler=_ImageHandler) -> str:
    server = ThreadingHTTPServer(('127.0.0.1', 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        host, port = server.server_address
        yield f'http://{host}:{port}/v1'
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def _read_report_scores(work_dir: Path, benchmark: str) -> dict:
    report_file = next(work_dir.glob(f'*/reports/*/{benchmark}.json'))
    report = json.loads(report_file.read_text(encoding='utf-8'))
    return {m['identity']['name'] + json.dumps(m['identity']['dimensions'], sort_keys=True): m['score']
            for m in report['metrics']}


def _scripted_probabilities(question: str, variants: list[str]) -> float:
    """Stand-in for the VQA judge: 1.0 when the image 'shows' the asked content, else 0.25.

    The fixture prompts are scripted so 'pig' questions score low and everything else high,
    exercising both the GM penalty and the per-skill corpus pooling.
    """
    return 0.25 if ('pig' in question or 'croissants' in question and 'How many' in question) else 1.0


def _stub_metric_init(monkeypatch, aggregation: str = 'gm') -> None:
    """Skip the real Qwen3-VL load; keep only the aggregation option."""
    from evalscope.metrics.vision.metrics import SoftTIFAScore

    def fake_init(self, model=None, device=None, cache_dir=None, aggregation='gm', **kwargs):
        self._aggregation = aggregation
        self._torch = None
        self._model = self._processor = None

    monkeypatch.setattr(SoftTIFAScore, '_init_once', fake_init)


class TestGeneval2FullPipeline:

    @pytest.mark.parametrize('aggregation', ['gm', 'am'])
    def test_run_geneval2(self, tmp_path, monkeypatch, aggregation):
        from evalscope.metrics.vision.metrics import SoftTIFAScore

        _stub_metric_init(monkeypatch, aggregation)

        def scripted(self, image_path, question, variants):
            return _scripted_probabilities(question, variants)

        monkeypatch.setattr(SoftTIFAScore, '_answer_probability', scripted)
        with _api_service() as api_url:
            task_cfg = TaskConfig(
                model='test-image-model',
                model_task=ModelTask.IMAGE_GENERATION,
                eval_type=EvalType.TEXT2IMAGE,
                api_url=api_url,
                api_key='test-key',
                work_dir=str(tmp_path),
                datasets=['geneval2'],
                dataset_args={
                    'geneval2': {
                        'dataset_id': str(FIXTURES / 'geneval2_data.jsonl'),
                        'metric_list': [{'SoftTIFAScore': {'aggregation': aggregation}}],
                    },
                },
            )
            run_task(task_cfg=task_cfg)

        rows = _read_report_scores(tmp_path, 'geneval2')
        overall_key = 'soft_tifa_score' + json.dumps({'scope': 'overall'}, sort_keys=True)
        count_key = 'soft_tifa_score' + json.dumps({'component': 'count'}, sort_keys=True)
        object_key = 'soft_tifa_score' + json.dumps({'component': 'object'}, sort_keys=True)
        attribute_key = 'soft_tifa_score' + json.dumps({'component': 'attribute'}, sort_keys=True)

        # Per-sample soft scores from the scripted judge; the fixture's four records have
        # differing question counts, so recompute the expectations from the same script.
        fixture = [json.loads(line) for line in (FIXTURES / 'geneval2_data.jsonl').read_text().splitlines()]
        per_prompt = []
        skill_num: dict = {}
        skill_den: dict = {}
        for record in fixture:
            scores = [
                _scripted_probabilities(question, answer_variants(question, answer))
                for question, answer in record['vqa_list']
            ]
            per_prompt.append(prompt_score(scores, aggregation))
            counts = skill_counts(record['skills'], scores)
            for skill, value in counts.items():
                skill_num[skill] = skill_num.get(skill, 0.0) + value['numerator']
                skill_den[skill] = skill_den.get(skill, 0.0) + value['denominator']

        # The report normalizes scores to 4 decimals.
        assert rows[overall_key] == pytest.approx(sum(per_prompt) / len(per_prompt), abs=1e-4)
        for key, skill in [(count_key, 'count'), (object_key, 'object'), (attribute_key, 'attribute')]:
            assert rows[key] == pytest.approx(skill_num[skill] / skill_den[skill], abs=1e-4)

    def test_scoring_failure_excludes_sample(self, tmp_path, monkeypatch):
        from evalscope.metrics.vision.metrics import SoftTIFAScore

        _stub_metric_init(monkeypatch)

        def fail(self, image_path, question, variants):
            raise RuntimeError('VQA model failed')

        monkeypatch.setattr(SoftTIFAScore, '_answer_probability', fail)
        with _api_service() as api_url:
            run_task(TaskConfig(
                model='test-image-model',
                model_task=ModelTask.IMAGE_GENERATION,
                eval_type=EvalType.TEXT2IMAGE,
                api_url=api_url,
                api_key='test-key',
                work_dir=str(tmp_path),
                datasets=['geneval2'],
                dataset_args={'geneval2': {'dataset_id': str(FIXTURES / 'geneval2_data.jsonl')}},
            ))

        rows = _read_report_scores(tmp_path, 'geneval2')
        assert not rows
        reviews = next(tmp_path.glob('*/reviews/*/geneval2_default.jsonl'))
        statuses = [
            review['sample_score']['score']['status']
            for review in map(json.loads, reviews.read_text(encoding='utf-8').splitlines())
        ]
        assert set(statuses) == {ScoreStatus.EXCLUDED}


class TestGeneval2SkillLabelIntegrity:

    def test_missing_skills_column_excludes_sample(self, tmp_path, monkeypatch):
        """A record without per-atom skill labels is excluded (fail-closed), never aborts aggregation."""
        from evalscope.metrics.vision.metrics import SoftTIFAScore

        _stub_metric_init(monkeypatch)

        def scripted(self, image_path, question, variants):
            return _scripted_probabilities(question, variants)

        monkeypatch.setattr(SoftTIFAScore, '_answer_probability', scripted)

        # Fixture copy with the 'skills' column stripped from one record.
        bad_lines = []
        for i, line in enumerate((FIXTURES / 'geneval2_data.jsonl').read_text(encoding='utf-8').splitlines()):
            row = json.loads(line)
            if i == 0:
                row.pop('skills')
            bad_lines.append(json.dumps(row))
        bad_path = tmp_path / 'geneval2_no_skills.jsonl'
        bad_path.write_text('\n'.join(bad_lines), encoding='utf-8')

        with _api_service() as api_url:
            run_task(TaskConfig(
                model='test-image-model',
                model_task=ModelTask.IMAGE_GENERATION,
                eval_type=EvalType.TEXT2IMAGE,
                api_url=api_url,
                api_key='test-key',
                work_dir=str(tmp_path),
                datasets=['geneval2'],
                dataset_args={'geneval2': {'dataset_id': str(bad_path)}},
            ))

        # The stripped record is excluded from aggregation; the rest still produce scores.
        rows = _read_report_scores(tmp_path, 'geneval2')
        assert rows  # remaining records aggregate normally
        reviews = next(tmp_path.glob('*/reviews/*/geneval2_default.jsonl'))
        records = [json.loads(line) for line in reviews.read_text(encoding='utf-8').splitlines()]
        statuses = [r['sample_score']['score']['status'] for r in records]
        assert statuses.count(ScoreStatus.EXCLUDED) == 1
        assert statuses.count(ScoreStatus.SUCCESS) == len(statuses) - 1
