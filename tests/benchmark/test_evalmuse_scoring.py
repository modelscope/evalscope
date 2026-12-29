# Copyright (c) Alibaba, Inc. and its affiliates.
import json
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from evalscope import TaskConfig, run_task
from evalscope.api.evaluator.cache import ReviewResult
from evalscope.api.registry import get_benchmark
from evalscope.benchmarks.text2image import evalmuse_adapter
from evalscope.constants import EvalType, ModelTask, ScoreStatus
from evalscope.metrics.vision.metrics import FGA_BLIP2Score


class OfflineFGA(FGA_BLIP2Score):
    def _init_once(self, device: str) -> None:
        assert device == 'cpu'
        self.model = self._score_images

    @staticmethod
    def _score_images(images: list[str], texts: list[dict[str, Any]]) -> list[list[float | dict[str, float]]]:
        [image_path], [metadata] = images, texts
        with Image.open(image_path) as image:
            value = image.getpixel((0, 0))[0] / 255
        if metadata['tags']:
            [tag] = metadata['tags']
            return [[{'overall_score': value, tag: value * 0.75}]]
        return [[value]]


@pytest.mark.parametrize('case', ['mixed', 'valid', 'all_failed'])
def test_evalmuse_scores_local_images(case: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    white, black, missing = (tmp_path / f'{name}.png' for name in ('white', 'black', 'missing'))
    Image.new('RGB', (2, 2), 'white').save(white)
    Image.new('RGB', (2, 2), 'black').save(black)
    records = [
        {'id': 'white', 'prompt': 'White block', 'tags': ['block (object)'], 'image_path': str(white)},
        {'id': 'black', 'prompt': 'Black block', 'image_path': str(black)},
        {'id': 'missing', 'prompt': 'Missing block', 'tags': ['block (object)'], 'image_path': str(missing)},
    ]
    rows = {'mixed': records, 'valid': records[:2], 'all_failed': records[2:]}[case]
    manifest = tmp_path / 'images.jsonl'
    manifest.write_text(''.join(json.dumps(row) + '\n' for row in rows), encoding='utf-8')
    monkeypatch.setattr(evalmuse_adapter, 'get_metric', lambda name: OfflineFGA)
    config = TaskConfig(
        model_id='local',
        model_task=ModelTask.IMAGE_GENERATION,
        eval_type=EvalType.TEXT2IMAGE,
        datasets=['evalmuse'],
        dataset_args={'evalmuse': {'dataset_id': str(manifest), 'metric_list': [{'FGA_BLIP2Score': {'device': 'cpu'}}]}},
        work_dir=str(tmp_path / 'run'),
        no_timestamp=True,
    )

    report = run_task(config)['evalmuse']
    reviews = next((tmp_path / 'run' / 'reviews').rglob('*.jsonl')).read_text(encoding='utf-8')
    items = [ReviewResult.model_validate_json(line).sample_score for line in reviews.splitlines()]
    scores = {Path(item.sample_metadata['image_path']).stem: item.score for item in items}
    summary = report.execution_summary
    failed_count = int(case != 'valid')
    scored_count = 0 if case == 'all_failed' else 2
    assert (report.score, report.num) == (0.5 if scored_count else None, scored_count)
    assert (summary.requested, summary.succeeded, summary.errored) == (len(rows), scored_count, failed_count)
    assert summary.incomplete == bool(failed_count)
    if scored_count:
        assert scores['black'].status is ScoreStatus.SUCCESS
        assert scores['black'].value == {'fga_blip2_score': 0.0}
        [component] = [metric for metric in report.metrics if metric.identity.dimensions == {'component': 'block_object'}]
        assert (component.score, component.num) == (0.75, 1)
    if failed_count:
        failed = scores['missing']
        assert failed.status is ScoreStatus.EXCLUDED
        assert failed.value == {}
        assert failed.prediction == str(missing)
        assert 'missing.png' in failed.metadata['metric_errors']['fga_blip2_score']


def test_evalmuse_scoring_version() -> None:
    assert get_benchmark('evalmuse').benchmark_meta.evaluation_version == 'v1.1'
