"""Post-hoc analysis tools that read EvalScope run outputs."""

from .compare import SampleMatch, compare_outcomes, compare_replicates, compare_runs, validate_model_selection
from .diagnosis import diagnose_benchmark, diagnose_run
from .feedback import FeedbackReport, analyze_feedback
from .feedback_records import AgentTask, CaseLabels, TaskBinding, Verdict
