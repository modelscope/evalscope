"""Write ASR transport, protocol and transcript-quality summaries."""

from __future__ import annotations

import json
import math
import os
from typing import Dict, Optional, Tuple

from evalscope.perf.arguments import Arguments
from evalscope.perf.plugin.datasets.asr_audio import ASRAudioDataset
from evalscope.perf.utils.benchmark_util import BenchmarkMetrics
from evalscope.perf.utils.db_util import calculate_percentiles, write_json_file
from evalscope.perf.utils.perf_constants import PercentileMetrics
from evalscope.perf.utils.perf_models import BenchmarkSummary, PercentileResult
from evalscope.utils.logger import get_logger

logger = get_logger()


def asr_summary(
    args: Arguments,
    metrics: BenchmarkMetrics,
    result_path: str,
) -> Tuple[BenchmarkSummary, PercentileResult]:
    """Separate wire success, native-format validity and reference-scored quality."""
    attempts = metrics.asr_attempts
    dataset = args.__pydantic_private__.get('_asr_dataset')
    if dataset is None and os.path.exists(args.outputs_dir):
        dataset = ASRAudioDataset(args)
    if args.api != 'asr' or attempts is None or dataset is None or args.dataset != 'asr_audio':
        raise ValueError('ASR summary requires attempt results and their prepared WAV dataset.')
    delivered = [row for row in attempts if row.delivered]
    judged = [row for row in delivered if row.quality_evaluated]
    protocol_ok = [row for row in delivered if row.body_valid and row.protocol_valid]
    threshold = dataset.dataset_args.wer_threshold
    correct = [
        row
        for row in judged
        if row.reference_correct and (threshold is None or row.edit_distance / row.reference_length <= threshold)
    ]
    floor = 0.0 if not attempts else min(row.data.start_time for row in attempts)
    ceiling = floor if not attempts else max(row.data.completed_time for row in attempts)
    completion_seconds = math.fsum(row.duration for row in delivered) or None
    wall = max(0.0, ceiling - floor)
    text_units = sum(row.reference_length for row in judged)
    errors: Dict[str, int] = {}
    for row in attempts:
        if row.error:
            errors[row.error] = errors.get(row.error, 0) + 1
    timestamps_valid: Optional[int] = None
    if dataset.dataset_args.protocol == 'vibevoice':
        timestamps_valid = sum(row.timestamps_valid is True for row in delivered)
    wer = sum(row.edit_distance for row in judged) / text_units if text_units else None
    repeat = dataset.dataset_args.repeat or 1
    summary = BenchmarkSummary(
        concurrency=args.parallel[0] if isinstance(args.parallel, list) else args.parallel,
        request_rate=args.rate[0] if isinstance(args.rate, list) else args.rate,
        total_requests=len(attempts),
        succeed_requests=len(delivered),
        failed_requests=len(attempts) - len(delivered),
        time_taken=wall,
        avg_latency=completion_seconds / len(delivered) if delivered else -1.0,
        request_throughput=len(delivered) / wall if wall > 0 else None,
        audio_seconds=dataset.seconds,
        audio_throughput=completion_seconds / wall if completion_seconds is not None and wall > 0 else None,
        audio_strict_valid_requests=sum(
            row.reference_correct and (threshold is None or row.edit_distance / row.reference_length <= threshold)
            for row in protocol_ok
        ),
        body_valid_requests=sum(row.body_valid for row in delivered),
        timestamp_valid_requests=timestamps_valid,
        quality_evaluated_requests=len(judged),
        reference_correct_requests=len(correct),
        wer_of_delivered=wer,
        reference_wer_threshold=threshold,
        source_audio_sha256=dataset.digest,
    )
    report = {
        'meta': {
            'audio_seconds': dataset.seconds,
            'logical_audio_seconds': dataset.audio_seconds,
            'repeat': repeat,
            'source_audio_sha256': dataset.digest,
            'protocol': dataset.dataset_args.protocol,
            'language': dataset.dataset_args.language,
        },
        'requests': len(attempts),
        'delivered': len(delivered),
        'window_seconds': wall,
        'completion_seconds': completion_seconds,
        'audio_seconds_processed': completion_seconds,
        'audio_throughput': summary.audio_throughput,
        'logical_audio_throughput': summary.audio_throughput * repeat if summary.audio_throughput is not None else None,
        'body_valid': summary.body_valid_requests,
        'timestamp_valid': timestamps_valid,
        'protocol_valid': len(protocol_ok),
        'strict_valid': summary.audio_strict_valid_requests,
        'quality_evaluated': len(judged),
        'correct_transcripts': len(correct),
        'wer': wer,
        'error_counts': errors,
    }
    labels = ['min', '1%', '5%', '10%', '25%', '50%', '75%', '90%', '95%', '99%', 'max']
    ranks = [0, 1, 5, 10, 25, 50, 75, 90, 95, 99, 100]
    percentile_rows = []
    if delivered:
        latency = calculate_percentiles([row.duration * 1000 for row in delivered], ranks)
        arrivals = calculate_percentiles([row.data.completed_time - floor for row in attempts], ranks)
        for label, rank in zip(labels, ranks):
            row = {'Percentile': label, PercentileMetrics.COMPLETION_LATENCY: latency[rank]}
            rates = args.rate if isinstance(args.rate, list) else [args.rate]
            if rates == [-1.0]:
                row['Response arrival (s)'] = arrivals[rank]
            percentile_rows.append(row)
    write_json_file(summary.to_dict(), os.path.join(result_path, 'benchmark_summary.json'))
    write_json_file(percentile_rows, os.path.join(result_path, 'benchmark_percentile.json'))
    with open(os.path.join(result_path, 'asr_metrics.json'), 'w', encoding='utf-8') as file:
        json.dump(report, file, indent=2, ensure_ascii=False, allow_nan=False)
    percentile_result = PercentileResult.from_list(percentile_rows)
    logger.info('\nBenchmarking summary:\n' + summary.to_table())
    if percentile_result.rows:
        logger.info('\nPercentile results:\n' + percentile_result.to_table())
    return summary, percentile_result
