import re
from typing import Any, Dict, List, Literal, Optional, Set, Tuple, Union

from evalscope.api.dataset import Sample
from evalscope.api.messages import ChatMessage
from evalscope.api.messages.content import Content, ContentAudio, ContentImage, ContentText, ContentVideo
from evalscope.utils import get_logger
from evalscope.utils.io_utils import bytes_to_base64, compress_image_to_limit, parse_size
from evalscope.utils.media_utils import (
    SUPPORTED_AUDIO_FORMATS,
    SUPPORTED_VIDEO_FORMATS,
    guess_audio_format,
    guess_video_format,
)

from .default_data_adapter import DefaultDataAdapter

logger = get_logger()

MediaType = Literal['audio', 'image', 'video']
MEDIA_PLACEHOLDER_PATTERN = re.compile(r'<(image|video|audio)[_ ](\d+)>')

# Media types whose payload carries an explicit format hint; images have no ContentImage.format field.
SUPPORTED_MEDIA_FORMATS: Dict[str, Tuple[str, ...]] = {
    'audio': SUPPORTED_AUDIO_FORMATS,
    'video': SUPPORTED_VIDEO_FORMATS,
}


class VisionLanguageAdapter(DefaultDataAdapter):
    """Adapter for vision-language benchmarks. e.g., image captioning, visual question answering, etc."""

    MAX_IMAGES: int = 100
    MAX_VIDEOS: int = 100
    MAX_AUDIOS: int = 100

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        # Optional image size limit; None means no compression is applied.
        # Can be configured via dataset_args: {'<benchmark_name>': {'max_image_bytes': <int|str>}}
        # Accepts integers (bytes) or human-readable strings like '5mb', '500kb', '1.5gb'.
        self._max_image_bytes: Optional[int] = parse_size(self._benchmark_meta.max_image_bytes)
        self._missing_media_warned: Set[str] = set()

    def _image_bytes_to_base64(
        self, image_bytes: bytes, default_format: str = 'png', guess_mimetype: bool = False
    ) -> str:
        """Convert raw image bytes to a base64 data-URI, compressing first if needed.

        This is the recommended helper for subclasses that obtain images as raw
        bytes.  It applies the optional size-limit compression configured via
        ``max_image_bytes`` before base64-encoding.

        Args:
            image_bytes (bytes): Raw image bytes.
            default_format (str): Image format used when no compression is
                applied.  Defaults to ``'png'``.

        Returns:
            str: Base64-encoded data-URI string with MIME header.
        """
        if self._max_image_bytes is not None:
            compressed_bytes, fmt = compress_image_to_limit(image_bytes, self._max_image_bytes)
            # compress_image_to_limit returns fmt='png' when no compression was applied,
            # which is a sentinel value — not the actual image format.  In that case,
            # fall back to the caller's default_format for the correct MIME type.
            if fmt == 'png':
                fmt = default_format
            return bytes_to_base64(compressed_bytes, format=fmt, add_header=True, guess_mimetype=guess_mimetype)
        return bytes_to_base64(image_bytes, format=default_format, add_header=True, guess_mimetype=guess_mimetype)

    def _parse_text_with_images(self, text: str, image_map: Dict[int, str]) -> List[Content]:
        """
        Parse text and replace <image x> placeholders with actual images.

        Args:
            text (str): Text containing <image x> placeholders
            image_map (dict): Mapping from image number to base64 encoded image

        Returns:
            list: List of Content objects (text and images interleaved)
        """
        return self._parse_text_with_media(text=text, image_map=image_map)

    def _parse_text_with_media(
        self,
        text: str,
        image_map: Optional[Dict[int, Union[str, Dict[str, Any]]]] = None,
        video_map: Optional[Dict[int, Union[str, Dict[str, Any]]]] = None,
        audio_map: Optional[Dict[int, Union[str, Dict[str, Any]]]] = None,
    ) -> List[Content]:
        """
        Parse text and replace <image x>/<video x>/<audio x> placeholders with media content.
        """
        image_map = image_map or {}
        video_map = video_map or {}
        audio_map = audio_map or {}
        content_list: List[Content] = []

        last_end = 0

        for match in MEDIA_PLACEHOLDER_PATTERN.finditer(text):
            # Add text before the image placeholder
            if match.start() > last_end:
                text_segment = text[last_end : match.start()]
                if text_segment.strip():
                    content_list.append(ContentText(text=text_segment))

            media_type = match.group(1)
            media_num = int(match.group(2))
            if media_type == 'image' and image_map.get(media_num):
                content_list.append(self._content_image_from_value(image_map[media_num]))
            elif media_type == 'video' and video_map.get(media_num):
                content_list.append(self._content_video_from_value(video_map[media_num]))
            elif media_type == 'audio' and audio_map.get(media_num):
                content_list.append(self._content_audio_from_value(audio_map[media_num]))
            else:
                self._warn_missing_media(media_type, media_num)

            last_end = match.end()

        # Add remaining text after last image
        if last_end < len(text):
            remaining_text = text[last_end:]
            if remaining_text.strip():
                content_list.append(ContentText(text=remaining_text))

        return content_list

    def _warn_missing_media(self, media_type: str, media_num: int) -> None:
        """Report an unresolved placeholder once per index, so sparse datasets stay diagnosable."""
        placeholder = f'<{media_type} {media_num}>'
        if placeholder in self._missing_media_warned:
            return
        self._missing_media_warned.add(placeholder)
        logger.warning(f'No {media_type} supplied for {placeholder}; dropping the placeholder from the prompt.')

    def _normalize_media_value(
        self,
        media_value: Union[str, Dict[str, Any]],
        *,
        media_type: MediaType,
        media_format: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Normalize one raw media cell into a payload dict whose ``url`` key holds the resolved media.

        Accepts a plain string (local path, URL or data URI), an undecoded Hugging Face dict
        (``{'path': ...}`` or ``{'bytes': ...}``, the latter converted to a base64 data URI) or an
        API-ready dict keyed by ``url`` / ``data`` / ``<media_type>``. Keys other than the payload
        are preserved, so video hints such as ``start`` / ``end`` / ``fps`` survive.

        Args:
            media_value (str | dict): Raw cell value taken from the record.
            media_type (MediaType): Media family the cell belongs to.
            media_format (str, optional): Format hint from the ``<media_type>_<n>_format`` column.

        Returns:
            Dict[str, Any]: Payload with a resolved ``url`` key plus ``format`` and any extra keys.

        Raises:
            ValueError: The dict holds no recognizable payload, the bytes do not decode to
                *media_type*, or the resolved format is unsupported for *media_type*.
        """
        if isinstance(media_value, str):
            normalized_value: Dict[str, Any] = {}
            url = media_value
        else:
            normalized_value = dict(media_value)
            # popping both keys keeps a stale path out of the payload when bytes win
            bytes_obj = normalized_value.pop('bytes', None)
            path = normalized_value.pop('path', None)

            if isinstance(bytes_obj, (bytes, bytearray)):
                if media_type == 'image':
                    url = self._image_bytes_to_base64(bytes_obj, guess_mimetype=True)
                else:
                    url = bytes_to_base64(bytes_obj, add_header=True, guess_mimetype=True)
                # fail closed: a mimetype outside the expected family means the column is mislabeled
                if not url.startswith(f'data:{media_type}/'):
                    raise ValueError(f'{media_type.title()} is invalid as base64 {media_type}, got {url[:30]!r}...')
            elif isinstance(path, str):
                url = path
            else:
                # for future-migration, openai format, include 'url', 'data', or 'video'/'image'/'audio' keys
                payload = media_value.get('url') or media_value.get('data') or media_value.get(media_type)
                if not isinstance(payload, str):
                    raise ValueError(
                        f'Expected media dict with one of "path", "bytes", "url", "data", or "{media_type}" keys, got {media_value!r}'
                    )
                url = payload

        normalized_value.setdefault('format', media_format)
        resolved_format = normalized_value['format']
        supported_formats = SUPPORTED_MEDIA_FORMATS.get(media_type)
        if resolved_format and supported_formats and resolved_format not in supported_formats:
            raise ValueError(
                f'Unsupported {media_type} format {resolved_format!r}, expected one of {supported_formats}'
            )
        normalized_value['url'] = url
        return normalized_value

    def _extract_media(
        self,
        record: Dict[str, Any],
        media_type: MediaType,
        indices: Optional[Set[int]] = None,
    ) -> Dict[int, Dict[str, Any]]:
        """Collect and normalize every media cell of *media_type* found in one record.

        Indexed columns (``image_1`` .. ``image_<MAX_IMAGES>``) take precedence over the plural list
        column (``images``), which is intentionally unbounded because long-context benchmarks such as
        OCR may carry more media than the indexed limit allows. Absent cells (``None`` or ``''``) are
        skipped, leaving their placeholders unresolved rather than failing the whole record.

        Args:
            record (dict): Raw record from the dataset.
            media_type (MediaType): Media family to collect.
            indices (Optional[Set[int]]): Specific 1-based indices to collect.
                When omitted, collect every available media value.

        Returns:
            Dict[int, Dict[str, Any]]: 1-based media index to payload, shaped by
                :meth:`_normalize_media_value`.

        Raises:
            TypeError: The plural column is not a list, or a cell is neither a string nor a dict.
            ValueError: A cell cannot be normalized; the message names the offending index.
        """
        if indices == set():
            return {}

        max_media = {'audio': self.MAX_AUDIOS, 'image': self.MAX_IMAGES, 'video': self.MAX_VIDEOS}[media_type]
        raw_media: Dict[int, Any] = {}
        media_formats: Dict[int, Optional[str]] = {}

        indexed_indices = (
            range(1, max_media + 1)
            if indices is None
            else sorted(index for index in indices if 1 <= index <= max_media)
        )
        for index in indexed_indices:
            value = record.get(f'{media_type}_{index}')
            if value is None or value == '':
                continue
            raw_media[index] = value
            if media_type in SUPPORTED_MEDIA_FORMATS:
                media_formats[index] = record.get(f'{media_type}_{index}_format')

        if not raw_media:
            media_list = record.get(f'{media_type}s')
            if not media_list:
                return {}
            if not isinstance(media_list, list):
                raise TypeError(f'"{media_type}s" must be a list of media values, got {type(media_list).__name__}.')
            raw_media = {
                i + 1: media
                for i, media in enumerate(media_list)
                if (indices is None or i + 1 in indices) and media is not None and media != ''
            }

        media_map: Dict[int, Dict[str, Any]] = {}
        for index, value in raw_media.items():
            # Hugging Face media columns surface undecoded values as dicts.
            if not isinstance(value, (str, dict)):
                raise TypeError(
                    f'Expect {index}th {media_type} as string (path, URL, or base64) or undecoded dict, '
                    f'got {type(value)}'
                )

            try:
                media_map[index] = self._normalize_media_value(
                    value,
                    media_type=media_type,
                    media_format=media_formats.get(index),
                )
            except ValueError as e:
                raise ValueError(f'Failed to parse {index}th {media_type}: {value!r}') from e
        return media_map

    @staticmethod
    def _content_video_from_value(video_value: Union[str, Dict[str, Any]]) -> ContentVideo:
        if isinstance(video_value, dict):
            video = video_value.get('url')
            if not video:
                raise ValueError(f'Video payload must include "url", got {video_value!r}')
            video_format = video_value.get('format') or guess_video_format(video)
            start = video_value.get('start')
            end = video_value.get('end')
            fps = video_value.get('fps')
        else:
            video = video_value
            video_format = guess_video_format(video)
            start = None
            end = None
            fps = None
        return ContentVideo(video=video, format=video_format, start=start, end=end, fps=fps)

    @staticmethod
    def _content_audio_from_value(audio_value: Union[str, Dict[str, Any]]) -> ContentAudio:
        if isinstance(audio_value, dict):
            audio = audio_value.get('url')
            if not audio:
                raise ValueError(f'Audio payload must include "url", got {audio_value!r}')
            audio_format = audio_value.get('format') or guess_audio_format(audio)
        else:
            audio = audio_value
            audio_format = guess_audio_format(audio)
        return ContentAudio(audio=audio, format=audio_format)

    @staticmethod
    def _content_image_from_value(image_value: Union[str, Dict[str, Any]]) -> ContentImage:
        if isinstance(image_value, dict):
            image = image_value.get('url')
            if not image:
                raise ValueError(f'Image payload must include "url", got {image_value!r}')
        else:
            image = image_value
        return ContentImage(image=image)

    @staticmethod
    def _media_placeholder_indices(messages: List[Dict[str, Any]]) -> Dict[MediaType, Set[int]]:
        """Return media indices referenced by plain-text user messages."""
        indices: Dict[MediaType, Set[int]] = {'image': set(), 'video': set(), 'audio': set()}
        for message in messages:
            if not isinstance(message, dict) or message.get('role') != 'user':
                continue
            content = message.get('content')
            if not isinstance(content, str):
                continue
            for media_type, index in MEDIA_PLACEHOLDER_PATTERN.findall(content):
                indices[media_type].add(int(index))
        return indices

    def _resolve_media_placeholders(
        self,
        messages: List[Dict[str, Any]],
        image_map: Optional[Dict[int, Union[str, Dict[str, Any]]]] = None,
        video_map: Optional[Dict[int, Union[str, Dict[str, Any]]]] = None,
        audio_map: Optional[Dict[int, Union[str, Dict[str, Any]]]] = None,
    ) -> List[Dict[str, Union[str, Dict, List[Content], Any]]]:
        """Resolve media placeholders ``<image N>`` / ``<video N>`` / ``<audio N>``
        in message text with the corresponding media content.

        This is designed for records whose ``messages`` field follows the OpenAI
        chat-completion format (a list of {"role": "...", "content": "..."} dicts).
        It replaces placeholders in plain-text user-message ``content`` fields
        with ``list[Content]`` objects.

        Messages that already carry structured content and non-user messages are
        left untouched.

        This function does not validate the resulting messages; the caller should
        pass the output to :func:`chat_messages_from_openai` or a similar parser
        to ensure the final messages conform to a specific schema.

        Args:
            messages (List[Dict[str, Any]]): A list of message dicts that may
                contain plain-text content with media placeholders.
            image_map (Optional[Dict[int, Union[str, Dict[str, Any]]]]):
                Optional mapping of image id to path/URL/base64 values.
            video_map (Optional[Dict[int, Union[str, Dict[str, Any]]]]):
                Optional mapping of video id to path/URL/base64 values.
            audio_map (Optional[Dict[int, Union[str, Dict[str, Any]]]]):
                Optional mapping of audio id to path/URL/base64 values.

        Returns:
            List[Dict[str, Any]]: The updated messages list with placeholders
                resolved.  When *messages* is empty, an empty list is returned.
        """
        if not messages:
            return []

        image_map = image_map or {}
        video_map = video_map or {}
        audio_map = audio_map or {}

        updated_messages: List[Dict[str, Union[str, Dict, List[Content], Any]]] = []
        for message in messages:
            # skip type validation, waiting for a standard parser to check this
            if not isinstance(message, dict):
                updated_messages.append(message)
                continue

            # for now we resolve user plain-text content only
            # 1. {"role": "user", "content": "..."} triggers resolution (<image k> -> ContentImage)
            # 2. {"role": <other>} or {"content": [...]} bypasses resolution (already openai-structured)
            content = message.get('content')
            if message.get('role') != 'user' or not isinstance(content, str):
                updated_messages.append(message)
                continue

            if not MEDIA_PLACEHOLDER_PATTERN.search(content):
                updated_messages.append(message)
                continue

            content_list = self._parse_text_with_media(
                text=content,
                image_map=image_map,
                video_map=video_map,
                audio_map=audio_map,
            )
            if not content_list:
                updated_messages.append(message)
                continue
            # preserve all original message keys, only overwrites the content field
            updated_messages.append(dict(message) | {'content': content_list})

        # return without validation of values/types
        return updated_messages


class InlineMediaChoiceAdapter(VisionLanguageAdapter):
    """Render media placeholders in both the question and the shuffled options."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        # The cache identity stores a boolean, but the loader treats integer 0 as a shuffle seed.
        if not isinstance(self.shuffle_choices, bool):
            raise ValueError('shuffle_choices must be a boolean. Use the top-level seed for reproducible shuffling.')

    def _render_inline_choices(
        self,
        question: str,
        choices: List[str],
        template: str,
        message_metadata: Optional[Dict[str, Any]],
        **media: Dict[int, Dict[str, Any]],
    ) -> List[Content]:
        from evalscope.utils.multi_choices import prompt

        # The loader seeds its permutation from the original rendered message. Keep the
        # normalized media until post-processing so we need not decode or compress it twice.
        if message_metadata is not None and self.shuffle_choices:
            message_metadata['choice_prompt'] = {'question': question, 'template': template, 'media': media}
        text = prompt(question=question, choices=choices, template=template)
        return self._parse_text_with_media(text, **media)

    def process_sample_messages_input(self, sample: Sample, subset: str) -> List[ChatMessage]:
        """Rebuild the user message once the loader has remapped the answer letter."""
        messages = super().process_sample_messages_input(sample, subset)
        user = messages[-1]
        metadata = dict(user.metadata or {})
        source = metadata.pop('choice_prompt', None)
        if source is not None:
            content = self._render_inline_choices(
                source['question'], sample.choices, source['template'], None, **source['media']
            )
            messages[-1] = user.model_copy(update={'content': content, 'metadata': metadata or None})
        return messages


class ImageChoiceAdapter(VisionLanguageAdapter):
    """Single-question prompts with a leading text part followed by optional images.

    Keep the question in sample metadata so the prompt can be rendered again after
    the dataset loader permutes the choices and their target label.
    """

    def process_sample_messages_input(self, sample: Sample, subset: str) -> List[ChatMessage]:
        messages = super().process_sample_messages_input(sample, subset)
        if self.shuffle_choices is False or self.shuffle_choices is None:
            return messages

        from evalscope.utils.multi_choices import prompt

        user = messages[-1]
        text = prompt(question=sample.metadata['question'], choices=sample.choices, template=self.prompt_template)
        messages[-1] = user.model_copy(update={'content': [ContentText(text=text), *user.content[1:]]})
        return messages
