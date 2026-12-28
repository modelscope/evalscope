# Copyright (c) Alibaba, Inc. and its affiliates.
"""Blueprint modules for EvalScope service."""

# Register the additional routes on the existing reports blueprint.
from . import charts, diagnosis
from .eval import bp_eval
from .perf import bp_perf
from .reports import bp_reports
from .tasks import bp_tasks

__all__ = ['bp_eval', 'bp_perf', 'bp_reports', 'bp_tasks']
