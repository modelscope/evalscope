"""Post-hoc analysis tools that read EvalScope run outputs."""

from .compare import AgentTask, compare_replicates, compare_runs, validate_model_selection
from .diagnosis import diagnose_benchmark, diagnose_run
from .feedback import CaseLabels, FeedbackReport, Verdict, analyze_feedback
