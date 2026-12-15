import json
import re
from collections.abc import Iterator, Sequence
from hashlib import sha256
from io import BytesIO
from math import isfinite
from pathlib import Path
from statistics import mean
from typing import Any

_NUMBER = r'-?\d+(?:\.\d+)?'
_CLOCK = r'\d{1,2}:\d{2}(?::\d{2})?'
_DECIMAL = r'\d+(?:\.\d+)?'
_SUFFIX = r'(?:\s*(?:seconds?|secs?|s)\b)?'
_GAP = r"""[\s*_~`"']*"""
_START = r'\bstart(?:[_ ]*(?:time|sec|second))?'
_END = r'\bend(?:[_ ]*(?:time|sec|second))?'
_JOIN = r'(?:to|through|and|until|till|[–—-])'
_LETTER = re.compile(r'(?<![A-Z])[A-E](?![A-Z])')
RECOVERY_VIDEOS = {
    'oc_581': 'e848275da68b4e0c80565d8ae4538ffb8bf92b3d63bdd68e21236a2f5c20288c',
    'oc_779': 'a2f273f58b541ee4766021d9e03eaf61276d8ddca9f394c720b2bc8b0e954b68',
}


def read_media_path(root: Path, relative_path: str) -> Path:
    """Resolve an annotation path underneath the locally extracted release."""
    resolved = (root / relative_path).resolve()
    if not resolved.is_relative_to(root) or not resolved.is_file():
        raise FileNotFoundError(f'OmniCompass-VL media file {relative_path!r} is unavailable under {root}.')
    return resolved


def read_recovered_frames(cache: Path, video_id: str, count: int) -> Iterator[tuple[float, bytes]]:
    """Read manifest-verified frames for an officially repaired source video."""
    for manifest_path in sorted(cache.glob('*/sampling.json')):
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        identity = manifest['identity']
        if (
            identity['source_sha256'] != RECOVERY_VIDEOS[video_id]
            or identity['nframe'] != count
            or identity.get('max_side') != 640
            or identity.get('jpeg_quality') != 95
        ):
            continue
        frames = manifest['frames']
        times = [row['timestamp_sec'] for row in frames]
        if len(frames) != count or times != sorted(times) or not all(isfinite(time) for time in times):
            raise ValueError(f'Invalid OmniCompass-VL frame manifest: {manifest_path}')
        for row, time in zip(frames, times, strict=True):
            image = read_media_path(manifest_path.parent.resolve(), row['path']).read_bytes()
            if sha256(image).hexdigest() != row['sha256']:
                raise ValueError(f'OmniCompass-VL frame checksum mismatch: {manifest_path} / {row["path"]}')
            yield time, image
        return
    raise FileNotFoundError(
        f'No official recovery cache for {video_id} at {cache}. Run the upstream frame extractor with --nframe {count}.'
    )


def sample_frames(path: Path, count: int) -> Iterator[tuple[float, bytes]]:
    """Sample evenly spaced decoded frame indices with original presentation timestamps."""
    try:
        import av
    except ImportError as exc:
        raise ImportError('Install PyAV with pip install av to evaluate OmniCompass-VL.') from exc

    from PIL import Image

    with av.open(str(path)) as video:
        stream = video.streams.video[0]
        stream.thread_count = 1
        total = stream.frames
        if not total:
            total = sum(1 for _ in video.decode(stream))
            video.seek(stream.start_time or 0, stream=stream)
        if not total:
            raise ValueError(f'No video frames in {path}')
        indices = [round(index * (total - 1) / (count - 1)) for index in range(count)] if count > 1 else [total // 2]
        origin = (
            video.start_time / av.time_base
            if video.start_time is not None
            else float((stream.start_time or 0) * stream.time_base)
        )
        position = 0
        for index, frame in enumerate(video.decode(stream)):
            if index != indices[position]:
                continue
            if frame.is_corrupt or frame.pts is None:
                raise ValueError(f'Invalid sampled frame {index} in {path}')
            image = frame.to_image()
            image.thumbnail((640, 640), Image.Resampling.LANCZOS)
            with BytesIO() as buffer:
                image.save(buffer, format='JPEG', quality=95)
                encoded = buffer.getvalue()
            while position < count and indices[position] == index:
                yield float(frame.pts * frame.time_base) - origin, encoded
                position += 1
            if position == count:
                return
        raise ValueError(f'Decoded fewer frames than expected in {path}')


def _json_object(text: str) -> dict[str, Any]:
    decoder = json.JSONDecoder()
    for match in re.finditer(r'\{', text):
        try:
            parsed, _ = decoder.raw_decode(text, match.start())
        except json.JSONDecodeError:
            continue
        return parsed
    return {}


def _valid_interval(values: Sequence[Any]) -> tuple[float, float] | None:
    try:
        start, end = map(float, values)
    except (TypeError, ValueError):
        return None
    if isfinite(start) and isfinite(end) and 0 <= start <= end:
        return start, end
    return None


def _parsed_tg(response: str) -> tuple[float, float] | None:
    payload = _json_object(response)
    for start_key, end_key in (('start_time', 'end_time'), ('start_sec', 'end_sec')):
        result = _valid_interval((payload.get(start_key), payload.get(end_key)))
        if result is not None:
            return result
    for prefix, join, suffix, number, unit in (
        (r'\[', ',', r'\s*\]', _DECIMAL, _SUFFIX),
        (r'\[', ',', r'\s*\]', _CLOCK, ''),
        (_START + _GAP + r'(?:of|is|at|[:=])?', r'.{0,80}?' + _END + _GAP + r'(?:of|is|at|[:=])?', '', _CLOCK, ''),
        (
            _START + _GAP + r'(?:of|is|at|[:=])?',
            r'.{0,80}?' + _END + _GAP + r'(?:of|is|at|[:=])?',
            '',
            _DECIMAL,
            _SUFFIX,
        ),
        (r'\b(?:from|between|at|start(?:ing|s)?(?:\s+at)?)', _JOIN, '', _CLOCK, ''),
        (
            r'\b(?:from|between|at|start(?:ing|s)?(?:\s+at)?|occurs?(?:\s+(?:from|between))?)',
            _JOIN,
            '',
            _DECIMAL,
            _SUFFIX,
        ),
    ):
        pattern = rf'{prefix}{_GAP}({number}){unit}{_GAP}{join}{_GAP}({number}){unit}{suffix}'
        match = re.search(pattern, response, re.IGNORECASE | re.DOTALL)
        if match:
            if number == _CLOCK:
                values = [
                    sum(int(part) * 60**place for place, part in enumerate(reversed(clock.split(':'))))
                    for clock in match.groups()
                ]
            else:
                values = match.groups()
            result = _valid_interval(values)
            if result is not None:
                return result
    numbers = re.findall(rf'(?<![A-Za-z]){_NUMBER}', response)
    return _valid_interval(numbers[:2])


def _bounded_box(values: Any) -> tuple[float, float, float, float]:
    x1, y1, x2, y2 = map(float, values)
    if 0 <= x1 < x2 <= 1000 and 0 <= y1 < y2 <= 1000:
        return x1, y1, x2, y2
    raise ValueError('Expected a normalized bounding box with positive area.')


def _parsed_sg(response: str) -> list[tuple[float, float, float, float]] | None:
    payload = _json_object(response)
    try:
        if _valid_interval((payload.get('start_time'), payload.get('end_time'))) is not None:
            return [_bounded_box(payload['start_bbox']), _bounded_box(payload['end_bbox'])]
    except (KeyError, TypeError, ValueError):
        pass
    try:
        start, end = payload['boxes']
        if _valid_interval((start['timestamp_sec'], end['timestamp_sec'])) is not None:
            return [_bounded_box(start['bbox_xyxy_norm1000']), _bounded_box(end['bbox_xyxy_norm1000'])]
    except (KeyError, TypeError, ValueError):
        pass
    return None


def parse_response(task: str, response: str) -> Any:
    """Extract a time range, pair of boxes, or letter from a successful prediction."""
    if task == 'TG':
        return _parsed_tg(response)
    if task == 'SG':
        return _parsed_sg(response)
    answers = _LETTER.findall(response.upper())
    return answers[-1] if answers else None


def _region_iou(left: Sequence[float], right: Sequence[float]) -> float:
    dimensions = len(left) // 2
    left_size = right_size = overlap = 1.0
    for index in range(dimensions):
        end = index + dimensions
        left_size *= max(0.0, left[end] - left[index])
        right_size *= max(0.0, right[end] - right[index])
        overlap *= max(0.0, min(left[end], right[end]) - max(left[index], right[index]))
    union = left_size + right_size - overlap
    return overlap / union if union > 0 else 0.0


def region_scores(task: str, target: dict[str, Any], text: Any, image: Any) -> dict[str, float]:
    """Calculate per-setting overlap or accuracy and paired cross-specification consistency."""
    if task == 'QA':
        text_score = float(text == target['answer'])
        image_score = float(image == target['answer'])
        return {'text': text_score, 'text_image': image_score, 'cross_specification': text_score * image_score}

    if task == 'TG':
        regions = [(target['start_time'], target['end_time'])]
        text = [text] if text is not None else []
        image = [image] if image is not None else []
    else:
        regions = [target['start_bbox'], target['end_bbox']]
    text_scores = [_region_iou(expected, box) for expected, box in zip(regions, text or [])]
    image_scores = [_region_iou(expected, box) for expected, box in zip(regions, image or [])]
    paired = [min(a, b, _region_iou(x, y)) for a, b, x, y in zip(text_scores, image_scores, text or [], image or [])]
    return {
        'text': mean(text_scores) if text_scores else 0.0,
        'text_image': mean(image_scores) if image_scores else 0.0,
        'cross_specification': mean(paired) if paired else 0.0,
    }
