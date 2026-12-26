# Copyright (c) Alibaba, Inc. and its affiliates.
"""MJHQ-30K adapter: category-balanced Midjourney reference set scored with FID (arXiv:2402.17245)."""

import hashlib
import importlib
import json
import math
import os
import shutil
import tempfile
import zipfile
from pathlib import Path, PurePosixPath
from typing import Any, Dict, List, Optional, Tuple, Type

from evalscope.api.benchmark import BenchmarkMeta, Text2ImageAdapter
from evalscope.api.dataset import (
    DataLoader,
    Dataset,
    DatasetDict,
    Sample,
    build_dataset_from_records,
    download_dataset_file,
)
from evalscope.api.evaluator import TaskState
from evalscope.api.metric import AggScore, MetricSelector, SampleScore, Score
from evalscope.api.registry import register_benchmark
from evalscope.constants import FileConstants, HubType, ScoreStatus, Tags
from evalscope.report import Report
from evalscope.report.report import ReportKey, normalize_score
from evalscope.utils.logger import get_logger

logger = get_logger()

OFFICIAL_DATASET_ID = 'playgroundai/MJHQ-30K'
OFFICIAL_DATASET_URL = f'https://huggingface.co/datasets/{OFFICIAL_DATASET_ID}'
OFFICIAL_DATASET_REVISION = '15b0a659e066e763d0e9a6cd8f00e25f8af5e084'
METADATA_FILENAME = 'meta_data.json'
ARCHIVE_FILENAME = 'mjhq30k_imgs.zip'
CATEGORIES = (
    'animals',
    'art',
    'fashion',
    'food',
    'indoor',
    'landscape',
    'logo',
    'people',
    'plants',
    'vehicles',
)
FID_METRIC = 'fid'
MIN_FID_IMAGES = 2
REFERENCE_IMAGE_KEY = 'reference_image_path'
REFERENCE_KEY_FIELD = 'reference_key'
REFERENCE_MEMBER_FIELD = 'reference_member'
INSTALL_HINT = (
    'MJHQ-30K FID evaluation requires the optional clean-fid package. '
    "Install it with: pip install 'evalscope[mjhq_30k]'"
)
_CLEANFID_EXTENSIONS = {'bmp', 'jpg', 'jpeg', 'pgm', 'png', 'ppm', 'tif', 'tiff', 'webp'}
_LOCAL_REFERENCE_EXTENSIONS = ('.jpg', '.jpeg', '.png', '.webp')


def _load_cleanfid() -> Any:
    """Import clean-fid lazily so the benchmark registry works without the optional dependency."""
    try:
        return importlib.import_module('cleanfid.fid')
    except ImportError as exc:
        raise ImportError(INSTALL_HINT) from exc


def _require_cleanfid() -> None:
    _load_cleanfid()


def _resolve_fid_device() -> str:
    """Choose CUDA only when PyTorch exposes it; otherwise run on CPU."""
    try:
        import torch

        return 'cuda' if torch.cuda.is_available() else 'cpu'
    except Exception:
        return 'cpu'


def _is_valid_image_file(path: Any) -> bool:
    """Return whether ``path`` is a readable, decodable non-empty image file."""
    if not isinstance(path, (str, os.PathLike)):
        return False
    path_str = os.fspath(path)
    if not path_str.strip():
        return False
    image_path = Path(path_str)
    try:
        if not image_path.is_file() or image_path.stat().st_size <= 0:
            return False
        from PIL import Image

        with Image.open(image_path) as image:
            image.verify()
        return True
    except Exception:
        return False


def _validate_metadata_key(key: Any) -> str:
    if not isinstance(key, str) or not key or key in {'.', '..'}:
        raise ValueError(f'Invalid MJHQ-30K image key: {key!r}.')
    if any(character in key for character in ('/', '\\', ':', '\x00')):
        raise ValueError(f'Invalid MJHQ-30K image key: {key!r}.')
    return key


def _safe_destination(root: Path, member: str) -> Path:
    """Resolve a zip member below ``root`` and reject absolute or traversal paths."""
    if not isinstance(member, str) or not member or '\\' in member or ':' in member:
        raise ValueError(f'Invalid MJHQ-30K archive member: {member!r}.')
    member_path = PurePosixPath(member)
    if member_path.is_absolute() or any(part in {'', '.', '..'} for part in member_path.parts):
        raise ValueError(f'Invalid MJHQ-30K archive member: {member!r}.')
    if len(member_path.parts) != 2 or member_path.parts[0] not in CATEGORIES:
        raise ValueError(f'Invalid MJHQ-30K archive member: {member!r}.')
    destination = (root / member_path.parts[0] / member_path.parts[1]).resolve()
    if os.path.commonpath((str(root), str(destination))) != str(root):
        raise ValueError(f'MJHQ-30K archive member escapes the extraction directory: {member!r}.')
    return destination


def _extract_zip_members(
    archive_path: Path, extract_root: Path, members: List[str], force_redownload: bool = False
) -> None:
    """Extract only the requested archive members without writing outside ``extract_root``."""
    extract_root.mkdir(parents=True, exist_ok=True)
    resolved_root = extract_root.resolve()
    with zipfile.ZipFile(archive_path) as archive:
        for member in sorted(set(members)):
            destination = _safe_destination(resolved_root, member)
            if not force_redownload and destination.is_file() and destination.stat().st_size > 0:
                continue
            try:
                info = archive.getinfo(member)
            except KeyError as exc:
                raise ValueError(f'MJHQ-30K archive {archive_path} is missing member {member!r}.') from exc
            destination.parent.mkdir(parents=True, exist_ok=True)
            temp_name: Optional[str] = None
            try:
                with tempfile.NamedTemporaryFile(
                    prefix='.mjhq_extract_', dir=destination.parent, delete=False
                ) as temp_file:
                    temp_name = temp_file.name
                    with archive.open(info) as source:
                        shutil.copyfileobj(source, temp_file)
                os.replace(temp_name, destination)
            except BaseException:
                if temp_name is not None and os.path.exists(temp_name):
                    try:
                        os.unlink(temp_name)
                    except OSError:
                        pass
                raise


def _stage_images(paths: List[str], staging_dir: Path) -> None:
    """Link or copy images into an isolated staging directory for clean-fid."""
    staging_dir.mkdir(parents=True, exist_ok=True)
    for index, path in enumerate(paths):
        source = Path(path)
        suffix = source.suffix.lower()
        if suffix.lstrip('.') not in _CLEANFID_EXTENSIONS:
            suffix = '.png'
        destination = staging_dir / f'{index:08d}{suffix}'
        try:
            os.link(source, destination)
        except OSError:
            shutil.copy2(source, destination)


@register_benchmark(
    BenchmarkMeta(
        name='mjhq_30k',
        pretty_name='MJHQ-30K',
        paper_url='https://arxiv.org/abs/2402.17245',
        dataset_id=OFFICIAL_DATASET_URL,
        dataset_revision=OFFICIAL_DATASET_REVISION,
        hf_dataset_id=OFFICIAL_DATASET_ID,
        description="""
## Overview

MJHQ-30K measures the aesthetic quality of a text-to-image model with a category-balanced
set of Midjourney reference images and a corpus-level Fréchet Inception Distance (FID).

## Task Description

- **Task Type**: Text-to-image generation
- **Input**: A Midjourney prompt from one of ten categories
- **Output**: A generated image; FID compares the generated image distribution with the paired reference images
- **Domain**: Distribution-level aesthetic image quality

## Key Features

- 30,000 reference images and prompts, 3,000 per category: animals, art, fashion, food,
  indoor, landscape, logo, people, plants, and vehicles.
- Loads the official Hugging Face dataset `playgroundai/MJHQ-30K` at a pinned revision. The
  built-in dataset is hosted only on Hugging Face, so it loads from Hugging Face even though
  `dataset_hub` defaults to ModelScope; override the pinned revision through `dataset_revision`
  (or `hf_dataset_revision` together with `dataset_hub='huggingface'`), or pass
  `dataset_id`/`local_path` and the matching `dataset_hub` for a custom mirror. The dataset
  contains `meta_data.json`, per-category reference images, and the `mjhq30k_imgs.zip` archive.
  A local mirror may provide `meta_data.json` plus extracted `<category>/<key>.jpg` files or
  the zip archive.
- Reports per-category FID and an overall FID across all selected categories.

## Evaluation Notes

- Install `clean-fid` with `evalscope[mjhq_30k]`. The dependency is optional and is loaded
  lazily when inference starts, before the first generation request; CPU is selected
  automatically when CUDA is unavailable.
- FID is a corpus-level distance computed with `cleanfid.fid.compute_fid(reference_dir,
  generated_dir)` in the official `clean` mode (lower is better).
- Each selected prompt contributes its own reference image; `limit` and `subset_list` narrow
  generated images and references together. Repeated generations add generated images while
  each reference image is counted once.
- Missing or unreadable generated images are excluded from the FID set and reported as
  excluded, never scored as zero. FID requires at least two valid generated and reference
  images; otherwise the subset is not scored.
""",
        tags=[Tags.TEXT_TO_IMAGE],
        subset_list=list(CATEGORIES),
        metric_list=[FID_METRIC],
        primary_metric=MetricSelector(name=FID_METRIC, aggregation='corpus', dimensions={'scope': 'overall'}),
        few_shot_num=0,
        train_split=None,
        eval_split='test',
        evaluation_version='v1.0',
    )
)
class MJHQ30KAdapter(Text2ImageAdapter):
    """Load MJHQ-30K prompts/references and aggregate corpus-level FID."""

    doc_eval_type = 'text2image'
    aggregate_empty_scores = True
    include_empty_subset_aggregations = True
    _suppress_doc_sample_example = True

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._source_cache: Optional[Dict[str, Any]] = None
        self._records_cache: Optional[List[Dict[str, Any]]] = None
        self._fid_inputs: Dict[str, Tuple[List[str], List[str]]] = {}
        self._fid_reference_info: Dict[str, Dict[str, str]] = {}
        self._validated_reference_paths: set[str] = set()

    def load_dataset(self) -> DatasetDict:
        """Load prompts and references without requiring the optional scoring package."""
        self._fid_inputs.clear()
        self._fid_reference_info.clear()
        self._validated_reference_paths.clear()
        return super().load_dataset()

    def _on_inference_start(self, model: Any, sample: Sample) -> None:
        """Fail before generation starts when the optional FID dependency is unavailable."""
        _require_cleanfid()

    def _hub_source(self) -> Tuple[str, str, Optional[str]]:
        """Resolve dataset id, hub, and revision; the built-in source is hosted on Hugging Face."""
        if self.dataset_id == OFFICIAL_DATASET_URL:
            return OFFICIAL_DATASET_ID, HubType.HUGGINGFACE, self.dataset_revision
        return self.dataset_id, self.dataset_hub, self.dataset_revision

    def _cache_root(self, identifier: str) -> Path:
        digest = hashlib.sha1(identifier.encode('utf-8')).hexdigest()[:16]
        return Path(self.dataset_dir) / 'mjhq_30k' / f'ref_{digest}'

    @staticmethod
    def _metadata_digest(metadata_path: Path) -> str:
        try:
            return hashlib.sha256(metadata_path.read_bytes()).hexdigest()[:16]
        except OSError:
            return 'unavailable'

    def _resolve_source(self) -> Dict[str, Any]:
        """Resolve metadata and reference-image locations without downloading the image archive."""
        if self._source_cache is not None:
            return self._source_cache

        if self.dataset_id != OFFICIAL_DATASET_URL:
            local_root = Path(self.dataset_id)
            if local_root.is_dir():
                metadata_path = local_root / METADATA_FILENAME
                if not metadata_path.is_file():
                    raise FileNotFoundError(
                        f'MJHQ-30K local directory {local_root} does not contain {METADATA_FILENAME}.'
                    )
                archive_file = local_root / ARCHIVE_FILENAME
                archive_path: Optional[Path] = archive_file if archive_file.is_file() else None
                extract_root = None
                if archive_path is not None:
                    # Read only the ZIP directory, even when an in-place replacement preserves size and mtime.
                    digest = hashlib.sha256()
                    try:
                        with zipfile.ZipFile(archive_path) as archive:
                            for entry in archive.infolist():
                                digest.update(f'{entry.filename}\0{entry.file_size}:{entry.CRC}\0'.encode())
                    except (OSError, zipfile.BadZipFile):
                        # A fully extracted dataset can still be used without reading the archive.
                        digest.update(b'unavailable')
                    extract_root = self._cache_root(
                        f'local:{local_root.resolve()}:{self._metadata_digest(metadata_path)}:{digest.hexdigest()}'
                    )
                direct_root = extract_root is None or any((local_root / category).is_dir() for category in CATEGORIES)
                images_root = local_root if direct_root else extract_root
                self._source_cache = {
                    'remote': False,
                    'metadata_path': metadata_path,
                    'images_root': images_root,
                    'extract_root': extract_root,
                    'archive_path': archive_path,
                    'direct_root': direct_root,
                }
                return self._source_cache

            if local_root.exists():
                raise ValueError(
                    f'MJHQ-30K local_path must be a directory containing {METADATA_FILENAME}: {local_root}'
                )

        data_id, source, revision = self._hub_source()
        metadata_path = Path(
            download_dataset_file(
                data_id,
                METADATA_FILENAME,
                data_source=source,
                revision=revision,
                force_redownload=self.force_redownload,
                cache_dir=self.dataset_dir,
            )
        )
        metadata_key = f'{metadata_path.resolve()}:{self._metadata_digest(metadata_path)}'
        images_root = self._cache_root(f'remote:{source}:{data_id}@{revision or ""}:{metadata_key}')
        self._source_cache = {
            'remote': True,
            'metadata_path': metadata_path,
            'images_root': images_root,
            'extract_root': images_root,
            'archive_path': None,
            'direct_root': False,
            'data_id': data_id,
            'source': source,
            'revision': revision,
        }
        return self._source_cache

    def _reference_path(
        self,
        images_root: Path,
        extract_root: Optional[Path],
        category: str,
        key: str,
        direct_root: bool,
    ) -> Path:
        if direct_root:
            for extension in _LOCAL_REFERENCE_EXTENSIONS:
                candidate = images_root / category / f'{key}{extension}'
                if candidate.is_file():
                    return candidate
            if extract_root is not None:
                return extract_root / category / f'{key}.jpg'
        return images_root / category / f'{key}.jpg'

    def _records(self) -> List[Dict[str, Any]]:
        if self._records_cache is not None:
            return self._records_cache

        source = self._resolve_source()
        metadata_path = Path(source['metadata_path'])
        try:
            raw_metadata = json.loads(metadata_path.read_text(encoding='utf-8'))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f'Failed to read MJHQ-30K metadata file {metadata_path}: {exc}') from exc
        if not isinstance(raw_metadata, dict) or not raw_metadata:
            raise ValueError(f'MJHQ-30K metadata file {metadata_path} must be a non-empty JSON object.')

        records = []
        for raw_key, entry in raw_metadata.items():
            key = _validate_metadata_key(raw_key)
            if not isinstance(entry, dict):
                raise ValueError(f'MJHQ-30K metadata entry for {key!r} must be an object.')
            category = entry.get('category')
            prompt = entry.get('prompt')
            if category not in CATEGORIES:
                raise ValueError(
                    f'MJHQ-30K metadata entry {key!r} has unknown category {category!r}; '
                    f'expected one of {list(CATEGORIES)}.'
                )
            if not isinstance(prompt, str) or not prompt.strip():
                raise ValueError(f'MJHQ-30K metadata entry {key!r} must contain a non-empty string prompt.')
            reference_path = self._reference_path(
                source['images_root'],
                source['extract_root'],
                category,
                key,
                direct_root=source['direct_root'],
            )
            records.append(
                {
                    'id': key,
                    'prompt': prompt,
                    'category': category,
                    REFERENCE_KEY_FIELD: key,
                    REFERENCE_MEMBER_FIELD: f'{category}/{key}.jpg',
                    REFERENCE_IMAGE_KEY: str(reference_path),
                }
            )
        self._records_cache = records
        return records

    def load_subset(self, subset: str, data_loader: Type[DataLoader]) -> Dataset:
        """Load one category subset through the standard record, shuffle, limit, and repeat flow."""
        del data_loader
        if subset not in CATEGORIES:
            raise ValueError(f'Unknown MJHQ-30K subset {subset!r}; expected one of {list(CATEGORIES)}.')
        source = self._resolve_source()
        records = [record for record in self._records() if record['category'] == subset]
        return build_dataset_from_records(
            records=records,
            sample_fields=self.record_to_sample,
            name=subset,
            location=str(source['metadata_path']),
            limit=self.limit,
            repeats=self.repeats,
            shuffle=self.shuffle,
            seed=self.seed,
            filter_func=self.sample_filter,
        )

    def record_to_sample(self, record: Dict[str, Any]) -> Sample:
        """Keep the prompt, category, and paired reference image in sample metadata."""
        return super().record_to_sample(record)

    def match_score(
        self, original_prediction: str, filtered_prediction: str, reference: str, task_state: TaskState
    ) -> Score:
        """Record the generated image path; corpus FID is computed once during aggregation."""
        del original_prediction, filtered_prediction, reference
        metadata = task_state.metadata or {}
        image_path = metadata.get(FileConstants.IMAGE_PATH, '')
        if isinstance(image_path, os.PathLike):
            image_path = os.fspath(image_path)
        reference_path = metadata.get(REFERENCE_IMAGE_KEY, '')
        if isinstance(reference_path, os.PathLike):
            reference_path = os.fspath(reference_path)
        score = Score(
            prediction=image_path,
            extracted_prediction=image_path,
            metadata={
                FileConstants.IMAGE_PATH: image_path,
                REFERENCE_IMAGE_KEY: reference_path,
                REFERENCE_KEY_FIELD: metadata.get(REFERENCE_KEY_FIELD, ''),
                REFERENCE_MEMBER_FIELD: metadata.get(REFERENCE_MEMBER_FIELD, ''),
            },
        )
        if not _is_valid_image_file(image_path):
            score.status = ScoreStatus.EXCLUDED
            score.explanation = f'MJHQ-30K requires a valid generated image file, got {image_path!r}.'
        return score

    def _resolve_archive_path(self) -> Optional[Path]:
        source = self._resolve_source()
        if source['archive_path'] is not None:
            return Path(source['archive_path'])
        if not source['remote']:
            return None
        archive_path = Path(
            download_dataset_file(
                source['data_id'],
                ARCHIVE_FILENAME,
                data_source=source['source'],
                revision=source['revision'],
                force_redownload=self.force_redownload,
                cache_dir=self.dataset_dir,
            )
        )
        source['archive_path'] = archive_path
        return archive_path

    @staticmethod
    def _reference_member(reference_path: str, sample_metadata: Dict[str, Any], score_metadata: Dict[str, Any]) -> str:
        """Derive the archive member when older cached reviews did not store it."""
        category = sample_metadata.get('category') or score_metadata.get('category') or ''
        key = (
            sample_metadata.get(REFERENCE_KEY_FIELD)
            or score_metadata.get(REFERENCE_KEY_FIELD)
            or Path(reference_path).stem
        )
        return f'{category}/{key}.jpg'

    def _ensure_reference_files(self, pending: Dict[str, Dict[str, str]]) -> None:
        """Ensure selected reference images exist in the extraction root."""
        source = self._resolve_source()
        missing: Dict[str, str] = {}
        for reference_path, info in pending.items():
            path = Path(reference_path)
            exists = path.is_file() and path.stat().st_size > 0
            force_extract = self.force_redownload and self._is_extraction_path(path)
            if exists and not force_extract:
                continue
            if source['extract_root'] is None:
                if exists:
                    continue
                raise FileNotFoundError(
                    f'MJHQ-30K reference image not found: {reference_path}. '
                    'Provide extracted category folders or place mjhq30k_imgs.zip beside meta_data.json.'
                )
            missing[reference_path] = info['member']

        if not missing:
            return

        archive_path = self._resolve_archive_path()
        if archive_path is None or not archive_path.is_file():
            raise FileNotFoundError(
                f'MJHQ-30K reference archive not found for {source["metadata_path"]}; '
                f'expected an extracted image or {ARCHIVE_FILENAME}.'
            )
        extract_root = Path(source['extract_root'])
        _extract_zip_members(
            archive_path,
            extract_root,
            list(missing.values()),
            force_redownload=self.force_redownload,
        )
        for reference_path in missing:
            if not Path(reference_path).is_file() or Path(reference_path).stat().st_size <= 0:
                raise FileNotFoundError(
                    f'MJHQ-30K archive extraction did not produce reference image: {reference_path}'
                )

    def _is_extraction_path(self, path: Path) -> bool:
        source = self._resolve_source()
        extract_root = source['extract_root']
        if extract_root is None:
            return False
        try:
            root = Path(extract_root).resolve()
            resolved_path = path.resolve()
            return os.path.commonpath((str(root), str(resolved_path))) == str(root)
        except ValueError:
            return False

    def _repair_reference_file(self, reference_path: str, member: str) -> bool:
        """Re-extract a corrupted cached reference when the archive is available."""
        source = self._resolve_source()
        extract_root = source['extract_root']
        if extract_root is None or not self._is_extraction_path(Path(reference_path)):
            return False
        archive_path = self._resolve_archive_path()
        if archive_path is None or not archive_path.is_file():
            return False
        _extract_zip_members(archive_path, Path(extract_root), [member], force_redownload=True)
        return True

    def _compute_fid(self, reference_dir: Path, generated_dir: Path) -> float:
        fid = _load_cleanfid()
        try:
            score = fid.compute_fid(
                str(reference_dir),
                str(generated_dir),
                mode='clean',
                device=_resolve_fid_device(),
                num_workers=0,
                batch_size=32,
                use_dataparallel=False,
            )
        except Exception as exc:
            raise RuntimeError(f'MJHQ-30K FID computation failed: {type(exc).__name__}: {exc}') from exc
        try:
            value = float(score)
        except (TypeError, ValueError) as exc:
            raise ValueError(f'MJHQ-30K FID computation returned a non-numeric value: {score!r}.') from exc
        if not math.isfinite(value):
            raise ValueError(f'MJHQ-30K FID computation returned a non-finite value: {value!r}.')
        return value

    def _compute_fid_for_paths(self, generated_paths: List[str], reference_paths: List[str]) -> float:
        with tempfile.TemporaryDirectory(prefix='mjhq30k_fid_') as staging_root:
            reference_dir = Path(staging_root) / 'reference'
            generated_dir = Path(staging_root) / 'generated'
            _stage_images(reference_paths, reference_dir)
            _stage_images(generated_paths, generated_dir)
            return self._compute_fid(reference_dir, generated_dir)

    def _validate_reference_files(
        self, reference_paths: List[str], pending_references: Dict[str, Dict[str, str]]
    ) -> None:
        for reference_path in reference_paths:
            if _is_valid_image_file(reference_path):
                continue
            member = pending_references.get(reference_path, {}).get('member')
            if member and self._repair_reference_file(reference_path, member) and _is_valid_image_file(reference_path):
                continue
            raise ValueError(f'MJHQ-30K reference image is missing or invalid: {reference_path}')

    def _pending_reference_info(self, reference_path: str) -> Dict[str, str]:
        info = self._fid_reference_info.get(reference_path)
        if info is not None:
            return info
        source = self._resolve_source()
        extract_root = source['extract_root']
        if extract_root is not None:
            try:
                relative = Path(reference_path).resolve().relative_to(Path(extract_root).resolve()).as_posix()
                relative_path = PurePosixPath(relative)
                if len(relative_path.parts) == 2 and relative_path.parts[0] in CATEGORIES:
                    return {'member': relative}
            except ValueError:
                pass
        raise ValueError(
            f'MJHQ-30K reference metadata is missing for {reference_path}; '
            'aggregate the subset with aggregate_subset() before generating the report.'
        )

    def _aggregate_fid(
        self, sample_scores: List[SampleScore], subset_label: str = ''
    ) -> Tuple[List[AggScore], List[str], List[str], Dict[str, Dict[str, str]]]:
        generated_paths: List[str] = []
        reference_by_path: Dict[str, str] = {}
        sample_ids: List[Any] = []
        skipped = 0
        pending_references: Dict[str, Dict[str, str]] = {}

        for sample in sample_scores:
            if not sample.score.status.is_usable:
                skipped += 1
                continue
            sample_metadata = sample.sample_metadata or {}
            score_metadata = sample.score.metadata or {}
            generated_path = score_metadata.get(FileConstants.IMAGE_PATH) or sample_metadata.get(
                FileConstants.IMAGE_PATH
            )
            reference_path = sample_metadata.get(REFERENCE_IMAGE_KEY) or score_metadata.get(REFERENCE_IMAGE_KEY)
            if isinstance(generated_path, os.PathLike):
                generated_path = os.fspath(generated_path)
            if isinstance(reference_path, os.PathLike):
                reference_path = os.fspath(reference_path)
            if not _is_valid_image_file(generated_path):
                logger.warning(
                    f'MJHQ-30K excluding sample {sample.sample_id}: generated image is missing or invalid '
                    f'({generated_path!r}).'
                )
                skipped += 1
                continue
            if not isinstance(reference_path, str) or not reference_path.strip():
                raise ValueError(f'MJHQ-30K sample {sample.sample_id} is missing {REFERENCE_IMAGE_KEY}.')
            resolved_reference = str(Path(reference_path))
            member = (
                sample_metadata.get(REFERENCE_MEMBER_FIELD)
                or score_metadata.get(REFERENCE_MEMBER_FIELD)
                or self._reference_member(reference_path, sample_metadata, score_metadata)
            )
            pending_references[resolved_reference] = {'member': str(member)}
            reference_by_path[resolved_reference] = resolved_reference
            generated_paths.append(str(Path(generated_path)))
            sample_ids.append(sample.sample_id)

        subset_suffix = f' subset {subset_label}' if subset_label else ''
        if not generated_paths:
            logger.warning(f'MJHQ-30K{subset_suffix}: no valid generated images.')
            return [], [], [], {}

        reference_paths = list(reference_by_path)
        if len(generated_paths) < MIN_FID_IMAGES or len(reference_paths) < MIN_FID_IMAGES:
            logger.warning(
                f'MJHQ-30K{subset_suffix}: '
                f'FID requires at least {MIN_FID_IMAGES} valid generated and reference images; '
                f'got {len(generated_paths)} generated and {len(reference_paths)} references.'
            )
            return [], generated_paths, reference_paths, pending_references

        self._ensure_reference_files(pending_references)
        self._validate_reference_files(reference_paths, pending_references)
        self._validated_reference_paths.update(reference_paths)

        score = self._compute_fid_for_paths(generated_paths, reference_paths)
        aggregate = AggScore(
            metric_name=FID_METRIC,
            aggregation='corpus',
            dimensions={'scope': 'overall'},
            score=score,
            num=len(generated_paths),
            ids=sample_ids,
            metadata={
                'generated_count': len(generated_paths),
                'reference_count': len(reference_paths),
                'excluded_samples': skipped,
            },
        )
        return [aggregate], generated_paths, reference_paths, pending_references

    def aggregate_scores(self, sample_scores: List[SampleScore]) -> List[AggScore]:
        """Compute one corpus-level FID for the valid generated images and paired references."""
        aggregates, _, _, _ = self._aggregate_fid(sample_scores)
        return aggregates

    def aggregate_subset(self, subset: str, sample_scores: List[SampleScore]) -> List[AggScore]:
        """Compute subset FID and retain all valid image inputs for the report-level overall FID."""
        aggregates, generated_paths, reference_paths, pending_references = self._aggregate_fid(
            sample_scores, subset_label=subset
        )
        self._fid_inputs[subset] = (generated_paths, reference_paths)
        self._fid_reference_info.update(pending_references)
        return aggregates

    def _ensure_overall_references(self, reference_paths: List[str]) -> None:
        reference_info = {
            reference_path: self._pending_reference_info(reference_path) for reference_path in reference_paths
        }
        pending: Dict[str, Dict[str, str]] = {}
        for reference_path in reference_paths:
            path = Path(reference_path)
            if (
                reference_path in self._validated_reference_paths
                and path.is_file()
                and path.stat().st_size > 0
                and not (self.force_redownload and self._is_extraction_path(path))
            ):
                continue
            self._validated_reference_paths.discard(reference_path)
            pending[reference_path] = reference_info[reference_path]
        if pending:
            self._ensure_reference_files(pending)
        self._validate_reference_files(reference_paths, reference_info)
        self._validated_reference_paths.update(reference_paths)

    def _empty_report(self, model_name: str) -> Report:
        return Report(
            name=f'{model_name}@{self.name}',
            dataset_name=self.name,
            dataset_pretty_name=self.pretty_name,
            dataset_description=self.description,
            model_name=model_name,
        )

    def _collect_report_inputs(self, scores: Dict[str, List[AggScore]]) -> Tuple[List[str], List[str]]:
        missing_subsets = [subset for subset in scores if subset not in self._fid_inputs]
        if missing_subsets:
            raise ValueError(
                f'MJHQ-30K overall FID requires image inputs for every subset; missing subset(s) '
                f'{missing_subsets!r}. Aggregate each subset with aggregate_subset() before generating the report.'
            )
        generated_paths: List[str] = []
        reference_paths: List[str] = []
        seen_references = set()
        for subset in scores:
            subset_generated, subset_references = self._fid_inputs[subset]
            generated_paths.extend(subset_generated)
            for reference_path in subset_references:
                if reference_path not in seen_references:
                    seen_references.add(reference_path)
                    reference_paths.append(reference_path)
        return generated_paths, reference_paths

    def _compute_overall_fid(self, generated_paths: List[str], reference_paths: List[str]) -> float:
        self._ensure_overall_references(reference_paths)
        return self._compute_fid_for_paths(generated_paths, reference_paths)

    def _on_generate_report(self, scores: Dict[str, List[AggScore]], model_name: str) -> Report:
        """Report the official overall FID across selected categories in addition to per-category FIDs."""
        if len(scores) == 1 and next(iter(scores.values())):
            return super()._on_generate_report(scores, model_name)

        generated_paths, reference_paths = self._collect_report_inputs(scores)
        has_subset_scores = any(scores.values())
        can_compute_overall = len(generated_paths) >= MIN_FID_IMAGES and len(reference_paths) >= MIN_FID_IMAGES

        if not has_subset_scores:
            if not can_compute_overall:
                return self._empty_report(model_name)
            overall = normalize_score(self._compute_overall_fid(generated_paths, reference_paths))
            overall_aggregate = AggScore(
                metric_name=FID_METRIC,
                aggregation='corpus',
                dimensions={'scope': 'overall'},
                score=overall,
                num=len(generated_paths),
                metadata={
                    'generated_count': len(generated_paths),
                    'reference_count': len(reference_paths),
                },
            )
            return super()._on_generate_report({ReportKey.overall_score: [overall_aggregate]}, model_name)

        report = super()._on_generate_report(scores, model_name)
        if len(scores) <= 1 or not can_compute_overall:
            return report
        nonempty_subsets = [subset for subset, aggregates in scores.items() if aggregates]
        if len(nonempty_subsets) == 1:
            only_generated, only_references = self._fid_inputs[nonempty_subsets[0]]
            if generated_paths == only_generated and reference_paths == only_references:
                return report
        metric = next((item for item in report.metrics if item.identity.name == FID_METRIC), None)
        if metric is None:
            return report
        overall = normalize_score(self._compute_overall_fid(generated_paths, reference_paths))
        metric.score = overall
        metric.macro_score = overall
        metric.num = len(generated_paths)
        for category in metric.categories:
            category.score = overall
            category.macro_score = overall
            category.num = len(generated_paths)
        return report
