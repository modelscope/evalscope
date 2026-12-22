# Copyright (c) Alibaba, Inc. and its affiliates.
"""GenEval 2 Soft-TIFA scoring, dataset loading and full-pipeline regressions.

The official evaluator is mirrored by the pure scoring core in
``evalscope/metrics/vision/soft_tifa_scoring.py`` and the scripted judge in the
pipeline test; no real VQA model or paid API is involved.
"""
import base64
import json
import os
import sys
import threading
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
from scipy.stats import gmean

from evalscope.api.evaluator import TaskState
from evalscope.api.metric import Score, SingletonMetric
from evalscope.api.registry import get_benchmark
from evalscope.config import TaskConfig
from evalscope.constants import EvalType, FileConstants, ModelTask, ScoreStatus
from evalscope.evaluation_versioning import ResolvedBenchmarkSpec, build_benchmark_identity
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

    def test_default_load_routes_to_pinned_hf_source(self, monkeypatch):
        """Without a local override the shared loader resolves the pinned HF revision."""
        from evalscope.api.dataset.loader import RemoteDataLoader
        from evalscope.benchmarks.text2image import geneval2_adapter

        captured = {}
        rows = [
            json.loads(line)
            for line in (FIXTURES / 'geneval2_data.jsonl').read_text(encoding='utf-8').splitlines()
        ]

        def fake_load(self):
            captured['data_id'] = self.data_id_or_path
            captured['data_source'] = self.data_source
            captured['version'] = self.version
            captured['split'] = self.split
            return geneval2_adapter.DictDataLoader(
                dict_list=rows,
                subset=self.subset,
                sample_fields=self.sample_fields,
            ).load()

        monkeypatch.setattr(RemoteDataLoader, 'load', fake_load)
        adapter = get_benchmark('geneval2', TaskConfig(model='test', eval_type='mock_llm'))
        data = adapter.load_dataset()['default']

        assert captured['data_id'] == geneval2_adapter._HF_DATASET_ID
        assert captured['data_source'] == 'huggingface'
        assert captured['version'] == geneval2_adapter._HF_DATASET_REVISION
        assert captured['split'] == 'test'
        assert len(data) == 4
        assert data[0].metadata['vqa_list'] == rows[0]['vqa_list']

    def test_hf_hub_setting_uses_base_loader(self, monkeypatch):
        """An explicit dataset_hub='huggingface' goes through the standard base flow."""
        from evalscope.api.benchmark.adapters.default_data_adapter import DefaultDataAdapter
        from evalscope.benchmarks.text2image import geneval2_adapter
        from evalscope.constants import HubType

        adapter = get_benchmark('geneval2', TaskConfig(model='test', eval_type='mock_llm'))
        recorded = {}
        rows = [
            json.loads(line)
            for line in (FIXTURES / 'geneval2_data.jsonl').read_text(encoding='utf-8').splitlines()
        ]

        def fake_base_load_subset(self, subset, data_loader):
            recorded['args'] = (self.dataset_hub, subset)
            return geneval2_adapter.DictDataLoader(
                dict_list=rows,
                subset=subset,
                sample_fields=self.record_to_sample,
            ).load()

        monkeypatch.setattr(DefaultDataAdapter, 'load_subset', fake_base_load_subset)
        adapter.dataset_hub = HubType.HUGGINGFACE
        result = adapter.load_dataset()

        assert recorded['args'] == (HubType.HUGGINGFACE, 'default')
        assert len(result['default']) == 4

    def test_custom_remote_override_uses_selected_hub(self, monkeypatch):
        """An explicit remote dataset_id on the default hub must be honored as selected.

        Regression: the pinned-HF default routing used to hijack explicit remote
        overrides, silently evaluating shi-labs/GenEval2 instead of the selected id.
        """
        from evalscope.api.dataset.loader import RemoteDataLoader
        from evalscope.benchmarks.text2image import geneval2_adapter
        from evalscope.constants import HubType

        captured = {}
        rows = [
            json.loads(line)
            for line in (FIXTURES / 'geneval2_data.jsonl').read_text(encoding='utf-8').splitlines()
        ]

        def fake_load(self):
            captured['data_id'] = self.data_id_or_path
            captured['data_source'] = self.data_source
            captured['version'] = self.version
            return geneval2_adapter.DictDataLoader(
                dict_list=rows,
                subset=self.subset,
                sample_fields=self.sample_fields,
            ).load()

        monkeypatch.setattr(RemoteDataLoader, 'load', fake_load)
        adapter = get_benchmark('geneval2', TaskConfig(
            model='test', eval_type='mock_llm',
            dataset_args={'geneval2': {'dataset_id': 'myteam/CustomData'}}))
        data = adapter.load_dataset()['default']

        # The loader must receive exactly what the user selected on the default hub.
        assert captured['data_id'] == 'myteam/CustomData'
        assert captured['data_source'] == HubType.MODELSCOPE
        assert captured['version'] == adapter.dataset_revision
        assert len(data) == 4
        assert data[0].input[0].content == 'a green backpack and a pig'

    def test_default_load_resolved_revision_matches_actual_load(self, monkeypatch):
        """The built-in source resolves hub/revision consistent with the actual load."""
        from evalscope.api.dataset.loader import RemoteDataLoader
        from evalscope.benchmarks.text2image import geneval2_adapter
        from evalscope.constants import HubType

        captured = {}
        rows = [
            json.loads(line)
            for line in (FIXTURES / 'geneval2_data.jsonl').read_text(encoding='utf-8').splitlines()
        ]

        def fake_load(self):
            captured['data_id'] = self.data_id_or_path
            captured['data_source'] = self.data_source
            captured['version'] = self.version
            return geneval2_adapter.DictDataLoader(
                dict_list=rows,
                subset=self.subset,
                sample_fields=self.sample_fields,
            ).load()

        monkeypatch.setattr(RemoteDataLoader, 'load', fake_load)
        adapter = get_benchmark('geneval2', TaskConfig(model='test', eval_type='mock_llm'))

        # The declared HF revision is exactly what the loader actually receives,
        # and the declared default-hub revision stays unset so explicit remote
        # overrides never inherit the built-in pin.
        source = adapter._benchmark_meta.dataset_source
        assert source.resolve_revision(HubType.HUGGINGFACE) == geneval2_adapter._HF_DATASET_REVISION
        assert source.resolve_revision(HubType.MODELSCOPE) is None

        adapter.load_dataset()
        assert captured['data_id'] == 'shi-labs/GenEval2'
        assert captured['data_source'] == HubType.HUGGINGFACE
        assert captured['version'] == geneval2_adapter._HF_DATASET_REVISION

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


class TestOfficialReferenceComparison:
    """End-to-end score parity with the official facebookresearch/GenEval2 evaluator.

    Opt-in: export ``GENEVAL2_OFFICIAL_REPO`` pointing at a local clone of the
    official repository. The official module is imported with stubbed
    ``transformers``/``torch`` (its model load happens at import time), then its
    ``send_message_with_image`` is replaced with the same scripted judge that
    drives the evalscope pipeline, so both implementations score identical
    inputs without a real VQA model.
    """

    @pytest.mark.parametrize('aggregation,method', [('gm', 'soft_tifa_gm'), ('am', 'soft_tifa_am')])
    def test_scores_match_official_implementation(self, tmp_path, monkeypatch, capsys, aggregation, method):
        repo_env = os.environ.get('GENEVAL2_OFFICIAL_REPO')
        if not repo_env:
            pytest.skip('set GENEVAL2_OFFICIAL_REPO to a local facebookresearch/GenEval2 clone')
        from evalscope.metrics.vision.metrics import SoftTIFAScore

        official = _load_official_evaluation(Path(repo_env))
        official.send_message_with_image = lambda prompt, image_filepath, answer_list=None: (
            'Yes', _scripted_probabilities(prompt, answer_list or []))

        fixture = [json.loads(line) for line in (FIXTURES / 'geneval2_data.jsonl').read_text(
            encoding='utf-8').splitlines()]
        image_dir = tmp_path / 'images'
        image_dir.mkdir()
        image_map = {}
        for index, record in enumerate(fixture):
            image_path = image_dir / f'{index}.png'
            image_path.write_bytes(_PNG_1PX)
            image_map[record['prompt']] = str(image_path)
        map_file = tmp_path / 'image_filepath_data.json'
        map_file.write_text(json.dumps(image_map), encoding='utf-8')
        out_file = tmp_path / 'official_scores.json'

        argv = sys.argv
        sys.argv = [
            'evaluation.py',
            '--benchmark_data', str(FIXTURES / 'geneval2_data.jsonl'),
            '--image_filepath_data', str(map_file),
            '--method', method,
            '--output_file', str(out_file),
        ]
        try:
            official.main()
        finally:
            sys.argv = argv
        official_score_lists = json.loads(out_file.read_text(encoding='utf-8'))
        official_total = float(capsys.readouterr().out.strip().split('Score: ')[1]) / 100

        _stub_metric_init(monkeypatch, aggregation)
        monkeypatch.setattr(SoftTIFAScore, '_answer_probability',
                            lambda self, image_path, question, variants: _scripted_probabilities(question, variants))
        with _api_service() as api_url:
            run_task(TaskConfig(
                model='test-image-model',
                model_task=ModelTask.IMAGE_GENERATION,
                eval_type=EvalType.TEXT2IMAGE,
                api_url=api_url,
                api_key='test-key',
                work_dir=str(tmp_path),
                datasets=['geneval2'],
                dataset_args={'geneval2': {
                    'dataset_id': str(FIXTURES / 'geneval2_data.jsonl'),
                    'metric_list': [{'SoftTIFAScore': {'aggregation': aggregation}}],
                }},
            ))

        rows = _read_report_scores(tmp_path, 'geneval2')
        overall_key = 'soft_tifa_score' + json.dumps({'scope': 'overall'}, sort_keys=True)
        evalscope_total = rows[overall_key]

        reviews = next(tmp_path.glob('*/reviews/*/geneval2_default.jsonl'))
        evalscope_soft_scores = [
            review['sample_score']['score']['metadata']['metric_metadata']['soft_tifa_score']['soft_scores']
            for review in map(json.loads, reviews.read_text(encoding='utf-8').splitlines())
        ]
        per_prompt_official = [
            gmean(scores) if aggregation == 'gm' else sum(scores) / len(scores)
            for scores in official_score_lists
        ]
        per_prompt_evalscope = [prompt_score(scores, aggregation) for scores in evalscope_soft_scores]

        # The official CLI reduces per-atom probabilities exactly like the evalscope core.
        assert sorted(per_prompt_official) == pytest.approx(sorted(per_prompt_evalscope), abs=1e-12)
        # The report rounds scores to 4 decimals; the official CLI prints 100 * mean(per-prompt).
        assert official_total == pytest.approx(evalscope_total, abs=1e-4)


def _load_official_evaluation(repo: Path):
    """Import the official evaluation.py without loading the real Qwen3-VL judge."""
    import importlib.util
    import types as module_types

    stub_torch = module_types.ModuleType('torch')
    stub_torch.nn = module_types.SimpleNamespace(functional=module_types.SimpleNamespace(softmax=lambda *args, **kwargs: None))  # noqa: E501
    stub_transformers = module_types.ModuleType('transformers')

    class _StubPretrained:
        @classmethod
        def from_pretrained(cls, *args, **kwargs):
            return cls()

    for name in ('AutoModelForCausalLM', 'AutoProcessor', 'AutoTokenizer', 'Qwen3VLForConditionalGeneration'):
        setattr(stub_transformers, name, type(name, (_StubPretrained,), {}))
    stub_transformers.GenerationConfig = type('GenerationConfig', (), {})

    saved = {name: sys.modules.get(name) for name in ('torch', 'transformers')}
    sys.modules['torch'] = stub_torch
    sys.modules['transformers'] = stub_transformers
    try:
        spec = importlib.util.spec_from_file_location('official_geneval2_evaluation', repo / 'evaluation.py')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        for name, original in saved.items():
            if original is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = original
    return module


class TestSavedDatasetIdentity:
    """The persisted spec must carry the hub/revision the load actually uses.

    Regression for the second #2389 review round: ``ResolvedBenchmarkSpec``
    used the declared ModelScope hub (no revision) while ``RemoteDataLoader``
    received the pinned Hugging Face mirror, so a mirror revision change was
    invisible to the persisted configuration and the cache fingerprint.
    """

    def _capture_loader(self, monkeypatch):
        from evalscope.api.dataset.loader import RemoteDataLoader
        from evalscope.benchmarks.text2image import geneval2_adapter

        captured = {}
        rows = [
            json.loads(line)
            for line in (FIXTURES / 'geneval2_data.jsonl').read_text(encoding='utf-8').splitlines()
        ]

        def fake_load(self):
            captured['data_id'] = self.data_id_or_path
            captured['data_source'] = self.data_source
            captured['version'] = self.version
            return geneval2_adapter.DictDataLoader(
                dict_list=rows,
                subset=self.subset,
                sample_fields=self.sample_fields,
            ).load()

        monkeypatch.setattr(RemoteDataLoader, 'load', fake_load)
        return captured, geneval2_adapter

    def test_saved_identity_matches_actual_load(self, monkeypatch):
        from evalscope.constants import HubType

        captured, module = self._capture_loader(monkeypatch)
        task_config = TaskConfig(model='test', eval_type='mock_llm')
        adapter = get_benchmark('geneval2', task_config)
        adapter.load_dataset()

        spec = ResolvedBenchmarkSpec.from_adapter(adapter, task_config)
        assert spec.dataset_id == module._HF_DATASET_ID
        assert spec.dataset_hub == HubType.HUGGINGFACE
        assert spec.dataset_revision == module._HF_DATASET_REVISION
        # The spec must agree with what RemoteDataLoader received.
        assert (spec.dataset_id, spec.dataset_hub, spec.dataset_revision) == (
            captured['data_id'], captured['data_source'], captured['version'],
        )

    def test_custom_modelscope_override_keeps_declared_source(self, monkeypatch):
        from evalscope.constants import HubType

        captured, _ = self._capture_loader(monkeypatch)
        task_config = TaskConfig(
            model='test', eval_type='mock_llm',
            dataset_args={'geneval2': {'dataset_id': 'myteam/CustomData'}})
        adapter = get_benchmark('geneval2', task_config)
        adapter.load_dataset()

        spec = ResolvedBenchmarkSpec.from_adapter(adapter, task_config)
        assert spec.dataset_id == 'myteam/CustomData'
        assert spec.dataset_hub == HubType.MODELSCOPE
        assert spec.dataset_revision is None
        assert (spec.dataset_id, spec.dataset_hub, spec.dataset_revision) == (
            captured['data_id'], captured['data_source'], captured['version'],
        )

    def test_mirror_revision_change_is_visible_to_cache_fingerprint(self, monkeypatch):
        from evalscope.benchmarks.text2image import geneval2_adapter

        self._capture_loader(monkeypatch)
        task_config = TaskConfig(model='test', eval_type='mock_llm')
        adapter = get_benchmark('geneval2', task_config)
        baseline = ResolvedBenchmarkSpec.from_adapter(adapter, task_config)
        first = build_benchmark_identity(baseline, 'v1.0', task_config)

        # The revision is baked into the registered meta; patch it there.
        monkeypatch.setattr(adapter._benchmark_meta, 'hf_dataset_revision', '0' * 40)
        rebased = ResolvedBenchmarkSpec.from_adapter(adapter, task_config)
        second = build_benchmark_identity(rebased, 'v1.0', task_config)

        assert rebased.dataset_revision == '0' * 40
        assert first.fingerprint != second.fingerprint

