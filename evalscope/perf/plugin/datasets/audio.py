"""Read file names for OpenAI multipart transcription without materializing audio in JSON."""

from __future__ import annotations

from typing import Any, Dict, Iterator

from evalscope.perf.arguments import Arguments
from evalscope.perf.plugin.datasets.base import DatasetPluginBase
from evalscope.perf.plugin.datasets.dataset_args import BaseDatasetArgs
from evalscope.perf.plugin.datasets.line_by_line import LineByLineDatasetPlugin
from evalscope.perf.plugin.registry import register_dataset


class AudioDatasetArgs(BaseDatasetArgs):
    """Select baseline JSONL records; file names belong under dataset path."""


@register_dataset('audio_file')
class AudioDatasetPlugin(DatasetPluginBase):
    """Use existing line-by-line datasets for explicit local audio file records."""

    args_schema = AudioDatasetArgs

    def __init__(self, query_parameters: Arguments) -> None:
        """Validate the file source while keeping the regular dataset loading path."""
        super().__init__(query_parameters)
        if not query_parameters.dataset_path:
            raise ValueError('--dataset-path is required for audio_file JSONL.')
        self.dataset = LineByLineDatasetPlugin(query_parameters)

    def dataset_line_by_line(self, dataset: str) -> Iterator[str]:
        """Read from the line-by-line dataset implementation."""
        return self.dataset.dataset_line_by_line(dataset)

    def build_messages(self) -> Iterator[Dict[str, Any]]:
        """Copy each JSONL object; the transport opens media only when needed."""
        for record in self.dataset.build_messages():
            if not isinstance(record, dict):
                raise ValueError('Audio JSONL records must be JSON objects.')
            yield dict(record)
