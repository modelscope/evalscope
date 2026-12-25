"""Execution-completeness accounting for native evaluations."""

from collections import defaultdict
from typing import Dict, List, Optional

from evalscope.api.dataset import Dataset
from evalscope.api.metric import SampleScore
from evalscope.api.metric.scorer import EXECUTION_INCOMPLETE
from evalscope.report import ExecutionSubset, ExecutionSummary


def is_pending_review(sample_score: SampleScore) -> bool:
    """Return whether a benchmark deliberately parked this unusable score for human review.

    Such a sample is an accounted outcome rather than an execution failure: it is reported
    separately from ``errored`` and still leaves the run incomplete.
    """
    score = sample_score.score
    return not score.status.is_usable and (score.metadata or {}).get('needs_review') is True


def is_execution_incomplete(sample_score: SampleScore) -> bool:
    """Return whether a sample's inference did not fully complete.

    A benchmark may keep a usable score when only part of its inference failed; it marks that
    sample with ``EXECUTION_INCOMPLETE`` so completeness accounting still reports it.
    """
    score = sample_score.score
    return not score.status.is_usable or (score.metadata or {}).get(EXECUTION_INCOMPLETE) is True


class ExecutionTracker:
    """Track failed work items independently from benchmark aggregation semantics."""

    def __init__(self) -> None:
        self._errors_by_subset: Dict[str, int] = defaultdict(int)

    def record_error(self, subset: str) -> None:
        """Record one work item that could not produce a usable sample score."""
        self._errors_by_subset[subset] += 1

    def summarize(
        self, dataset_dict: Dict[str, Dataset], sample_scores_by_subset: Dict[str, List[SampleScore]]
    ) -> ExecutionSummary:
        """Return report-ready completion counts after scoring has finished."""
        subsets = {}
        for subset, dataset in dataset_dict.items():
            scores = sample_scores_by_subset.get(subset, [])
            # A usable score may still describe a partially failed inference, and a benchmark
            # parks a sample it cannot score without missing evidence as an unusable score
            # flagged ``needs_review``. The former counts as an error; the latter is an accounted
            # outcome that is reported separately instead.
            unavailable = [item for item in scores if is_execution_incomplete(item)]
            pending_review = sum(is_pending_review(item) for item in unavailable)
            errored = self._errors_by_subset.get(subset, 0) + len(unavailable) - pending_review
            sample_ids = [item.sample_id for item in scores]
            active_sample_ids: Optional[List[int]] = None
            if all(
                isinstance(sample_id, int) and not isinstance(sample_id, bool) and 0 <= sample_id < len(dataset)
                for sample_id in sample_ids
            ):
                active_sample_ids = sorted(set(sample_ids))
            subsets[subset] = ExecutionSubset(
                requested=len(dataset),
                succeeded=len(scores) - len(unavailable),
                errored=errored,
                active_sample_ids=active_sample_ids,
            )
        requested = sum(summary.requested for summary in subsets.values())
        succeeded = sum(summary.succeeded for summary in subsets.values())
        errored = sum(summary.errored for summary in subsets.values())
        return ExecutionSummary(
            requested=requested,
            succeeded=succeeded,
            errored=errored,
            incomplete=succeeded < requested,
            subsets=subsets,
        )
