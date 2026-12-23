import threading
from functools import lru_cache
from typing import TYPE_CHECKING, Any, List, Literal, Optional, Tuple, Type

from pydantic import BaseModel, Field, create_model

from evalscope.api.evaluator import TaskState
from evalscope.api.metric import Score
from evalscope.constants import JudgeScoreType, JudgeStrategy, ScoreStatus, ScoringPolicy
from evalscope.metrics import LLMJudge
from evalscope.metrics.semantics.naming import canonicalize_producer_identity
from evalscope.utils.argument_utils import get_secret_value
from evalscope.utils.deprecation_utils import deprecated_warning
from evalscope.utils.logger import get_logger

if TYPE_CHECKING:
    from evalscope.api.benchmark import BenchmarkMeta
    from evalscope.api.judge import JudgeContext, JudgeDefinition, JudgeExecutor
    from evalscope.config import JudgeConfig, TaskConfig

logger = get_logger()


class _RatingVerdict(BaseModel):
    """The ``numeric`` judge contract: a reference-free 0-1 rating."""

    reasoning: str = ''
    score: float = Field(ge=0.0, le=1.0)


@lru_cache(maxsize=None)
def _correctness_model(labels: Tuple[str, ...]) -> Type[BaseModel]:
    """Build the JSON schema for the generic pattern-judge verdict."""
    return create_model('CorrectnessVerdict', reasoning=(str, ''), verdict=(Literal[labels], ...))


class LLMJudgeMixin:
    """
    Mixin class for LLM Judge functionality.
    """

    scoring_policy: ScoringPolicy = ScoringPolicy.RULE_DEFAULT
    """Declares what this benchmark's rule and judge paths can do. See :class:`ScoringPolicy`."""

    llm_judge_default: Optional[bool] = None
    """[Deprecated] Superseded by :attr:`scoring_policy`. Will be removed in v2.0.0."""

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """Map a legacy ``llm_judge_default`` declaration onto :attr:`scoring_policy`.

        ``True`` maps to ``JUDGE_DEFAULT`` rather than ``JUDGE_ONLY`` so a third-party adapter
        keeps rule scoring permitted.
        """
        super().__init_subclass__(**kwargs)
        legacy = cls.__dict__.get('llm_judge_default')
        if legacy is None or 'scoring_policy' in cls.__dict__:
            return
        deprecated_warning(
            logger,
            f'{cls.__name__} declares `llm_judge_default`, which is deprecated and will be removed in '
            'v2.0.0. Declare `scoring_policy` instead.',
        )
        cls.scoring_policy = ScoringPolicy.JUDGE_DEFAULT if legacy else ScoringPolicy.RULE_DEFAULT

    def __init__(self, benchmark_meta: 'BenchmarkMeta', task_config: Optional['TaskConfig'] = None):
        self._benchmark_meta = benchmark_meta
        self._task_config = task_config

        self._llm_judges: Optional[List[LLMJudge]] = None
        self._llm_judges_lock = threading.Lock()
        self._judge_executor: Optional['JudgeExecutor'] = None
        self._judge_executor_lock = threading.Lock()

        super().__init__()

    @property
    def llm_judges(self) -> List[LLMJudge]:
        """Every configured judge model, lazily built exactly once."""
        if self._llm_judges is None and self.use_llm_judge:
            with self._llm_judges_lock:
                if self._llm_judges is None:
                    self._llm_judges = self.init_llm_judges()
        return self._llm_judges or []

    @property
    def llm_judge(self) -> Optional[LLMJudge]:
        """The primary judge: the first one when several are configured."""
        judges = self.llm_judges
        return judges[0] if judges else None

    @llm_judge.setter
    def llm_judge(self, value: Optional[LLMJudge]):
        """Replace the configured judges with a single one."""
        self._llm_judges = [value] if value is not None else None
        # The executor is memoized around its judges, so it must not outlive them.
        self._judge_executor = None

    @property
    def judge_strategy(self) -> str:
        """Get the judge strategy from the task configuration."""
        return self._judge_config.strategy

    @property
    def _judge_config(self) -> 'JudgeConfig':
        """Return the evaluation judge configuration, with a clear error for metadata-only adapters."""
        if self._task_config is None:
            raise RuntimeError('LLM judge scoring requires a TaskConfig.')
        return self._task_config.judge

    @property
    def use_llm_judge(self) -> bool:
        """Check if LLM judge is enabled."""
        if self.judge_strategy == JudgeStrategy.RULE:
            return False
        elif self.judge_strategy in (JudgeStrategy.LLM, JudgeStrategy.LLM_RECALL):
            return True
        elif self.judge_strategy == JudgeStrategy.AUTO:
            return self.scoring_policy.judge_by_default
        else:
            logger.warning(f'Unknown judge strategy: {self.judge_strategy}. Defaulting to False.')
            return False

    def validate_judge_strategy(self) -> None:
        """Reject a judge configuration this benchmark cannot honour, before any model call.

        Without these checks the run fails at scoring time -- after the samples have been
        generated -- or silently reports an all-zero result.
        """
        if self._task_config is None:
            return
        strategy = self.judge_strategy
        name = self._benchmark_meta.name
        if strategy in (JudgeStrategy.RULE, JudgeStrategy.LLM_RECALL) and not self.scoring_policy.rule_supported:
            raise ValueError(
                f"Benchmark '{name}' has no usable rule-based scoring, so judge_strategy='{strategy}' "
                'cannot produce a meaningful score. '
                "Use judge.strategy='auto' or 'llm' with judge.models."
            )
        if self.use_llm_judge and not self._judge_config.models:
            raise ValueError(
                f"Benchmark '{name}' scores with an LLM judge under judge_strategy='{strategy}', "
                'so judge.models must be provided.'
            )

    def _judge_specs(self) -> List[dict]:
        """Return typed judge model specifications as model-construction dictionaries."""
        config = self._judge_config
        contract = config.contract.model_dump(exclude_none=True)
        return [
            {
                **spec.model_dump(exclude={'judge_id'}, exclude_none=True),
                **contract,
            }
            for spec in config.models
        ]

    def init_llm_judges(self) -> List[LLMJudge]:
        """Build every configured judge model.

        Returns:
            List[LLMJudge]: One judge per entry in ``judge.models``, empty for rule scoring.
        """
        if self.judge_strategy == JudgeStrategy.RULE:
            return []
        config = self._judge_config
        if not config.models:
            raise ValueError(
                'LLM judge model arguments must be provided for LLM-based judge strategies. '
                'Please check your task configuration.'
            )
        judges = [LLMJudge(**get_secret_value(spec)) for spec in self._judge_specs()]
        for judge, spec in zip(judges, config.models):
            judge.judge_id = spec.judge_id
        return judges

    # ------------------------------------------------------------------
    # Declarative judge path (evalscope.api.judge)
    # ------------------------------------------------------------------

    supports_position_swap: bool = False
    """Whether this benchmark has a meaningful pairwise placement dimension."""

    official_position_swap: bool = False
    """Whether the benchmark's official protocol judges both placements by default."""

    judge_metric_name: str = 'acc'
    """Metric key used by the generic single-verdict judge definition."""

    @property
    def judge_executor(self) -> 'JudgeExecutor':
        """Lazily build the one executor that owns every judge call for this benchmark."""
        from evalscope.api.judge import JudgeExecutor, JudgeExecutorConfig

        if self._judge_executor is None:
            with self._judge_executor_lock:
                if self._judge_executor is None:
                    self._judge_executor = JudgeExecutor(
                        self.llm_judges,
                        JudgeExecutorConfig(
                            repeats=self._judge_config.repeats,
                            position_swap=self._resolved_position_swap(),
                            aggregation=self._judge_config.aggregation,
                            min_valid_judges=self._judge_config.min_valid_judges,
                        ),
                    )
        return self._judge_executor

    def _resolved_position_swap(self) -> bool:
        """Resolve the user override against the benchmark's official position policy."""
        configured = self._judge_config.position_swap
        if configured == 'auto':
            return bool(self.official_position_swap)
        if not self.supports_position_swap:
            if configured == 'on':
                logger.warning(
                    f"Benchmark '{self._benchmark_meta.name}' has no pairwise position dimension; "
                    "ignoring judge.position_swap='on'."
                )
            return False
        return configured == 'on'

    def score_with_judge_contracts(
        self,
        original_prediction: str,
        filtered_prediction: str,
        reference: str,
        task_state: TaskState,
    ) -> Score:
        """Run this sample through the executor. Adapters do not override this."""
        from evalscope.api.judge import JudgeContext

        context = JudgeContext(
            task_state=task_state,
            original_prediction=original_prediction,
            filtered_prediction=filtered_prediction,
            reference=reference,
        )
        definition = self.judge_definition(context)
        if definition.immediate_score is not None:
            return definition.immediate_score.model_copy(
                update={
                    'metadata': {
                        **(definition.immediate_score.metadata or {}),
                        'judge_skipped': True,
                        'judge_skip_reason': definition.skip_reason,
                    }
                }
            )
        executor = self.judge_executor
        review = executor.execute(definition, context)
        return executor.build_score(
            definition,
            review,
            context,
            metadata={
                'source': 'llm_judge',
                'judge_strategy': self.judge_strategy,
                'model': self._judge_id(),
                'non_official_position_swap': self._task_config is not None
                and self._resolved_position_swap() != self.official_position_swap,
                **review.metadata,
            },
        )

    def judge_definition(self, context: 'JudgeContext') -> 'JudgeDefinition':
        """Declare this sample's judge review.

        The generic single-verdict contract supports both numeric and pattern judges. Adapters
        override it only for benchmark-owned labels, metrics, or multi-case workflows.
        """
        from evalscope.api.judge import JudgeDefinition

        judge = self._primary_judge()
        prompt = judge.build_prompt(
            pred=context.original_prediction,
            gold=context.reference,
            question=context.task_state.input_text,
        )
        if judge.score_type == JudgeScoreType.NUMERIC:
            return JudgeDefinition.numeric(
                prompt=prompt,
                schema_model=_RatingVerdict,
                metric_name=self.judge_metric_name,
                system_prompt=judge.system_prompt,
            )
        return JudgeDefinition.labels(
            prompt=prompt,
            schema_model=_correctness_model(tuple(sorted(judge.score_mapping))),
            scores={label: {self.judge_metric_name: score} for label, score in judge.score_mapping.items()},
            system_prompt=judge.system_prompt,
            main_score_name=self.judge_metric_name,
        )

    def _primary_judge(self) -> LLMJudge:
        """Return the first configured judge after lazy construction."""
        judge = self.llm_judge
        if judge is None:
            raise RuntimeError('LLM judge scoring requires at least one configured judge model.')
        return judge

    def _judge_id(self) -> str:
        """Return the primary judge identifier stored in a sample score."""
        judge = self._primary_judge()
        return str(getattr(judge, 'judge_id', None) or judge.model_id)

    def fallback_to_rule_score(self, rule_based_score: Score, judge_score: Score) -> Score:
        """Retain rule evidence when a ``JUDGE_DEFAULT`` review is unavailable."""
        fallback = self._align_fallback_rule_metric(rule_based_score, judge_score)
        fallback.status = (
            ScoreStatus.DEGRADED
            if rule_based_score.status.is_usable and rule_based_score.value
            else ScoreStatus.EXCLUDED
        )
        fallback.judge_summary = (
            judge_score.judge_summary.model_copy(update={'status': fallback.status})
            if judge_score.judge_summary is not None
            else None
        )
        fallback.metadata = {
            **(fallback.metadata or {}),
            **(judge_score.metadata or {}),
            'judge_unavailable': judge_score.status.value,
        }
        return fallback

    def _merge_scores(self, rule_based_score: Score, llm_score: Score) -> Score:
        """Merge the rule score with the judge score for the LLM_RECALL strategy.

        ``llm_recall`` exists to recover rule-based misses, so the judge can only raise the
        score: the result is ``max(rule, judge)``. A failed judge must not erase rule evidence.
        """
        rule_main_missing = (
            rule_based_score.main_score_name is not None
            and rule_based_score.main_score_name not in rule_based_score.value
        )
        if not rule_based_score.status.is_usable or not rule_based_score.value or rule_main_missing:
            llm_score = self._align_recovered_judge_metrics(rule_based_score, llm_score)

        if not rule_based_score.status.is_usable or not rule_based_score.value:
            merged = llm_score.model_copy(deep=True)
            merged.metadata = {**(rule_based_score.metadata or {}), **(llm_score.metadata or {})}
            return merged

        if not llm_score.status.is_usable or not llm_score.value:
            # The rule score stands, so the sample is still scored -- it just fell back.
            if rule_based_score.status is not ScoreStatus.DEGRADED:
                rule_based_score.status = ScoreStatus.FALLBACK
            rule_based_score.judge_summary = (
                llm_score.judge_summary.model_copy(update={'status': rule_based_score.status})
                if llm_score.judge_summary is not None
                else None
            )
            rule_based_score.metadata = {
                **(rule_based_score.metadata or {}),
                'judge_unavailable': llm_score.status.value,
            }
            return rule_based_score

        if rule_main_missing:
            # A missing primary metric must not redirect the judge into a surviving metric.
            for name, value in llm_score.value.items():
                if name in rule_based_score.value:
                    value = max(rule_based_score.value[name], value)
                rule_based_score.value[name] = value
            rule_based_score.main_score_name = llm_score.main_score_name or next(iter(llm_score.value))
        else:
            rule_value = float(rule_based_score.main_value or 0.0)
            judge_value = float(llm_score.main_value or 0.0)
            rule_based_score.main_value = max(rule_value, judge_value)
        rule_based_score.explanation = llm_score.explanation
        rule_based_score.metadata = {**(rule_based_score.metadata or {}), **(llm_score.metadata or {})}
        if rule_based_score.status is not ScoreStatus.DEGRADED:
            rule_based_score.status = llm_score.status
        rule_based_score.judge_summary = (
            llm_score.judge_summary.model_copy(update={'status': rule_based_score.status})
            if llm_score.judge_summary is not None
            else None
        )

        return rule_based_score

    def _align_fallback_rule_metric(self, rule_score: Score, judge_score: Score) -> Score:
        """Copy the rule score, storing its alias of the judge metric under the judge's raw key.

        Samples with a valid verdict use the judge's key, so aggregation combines both only if the
        fallback uses it too.
        """
        aligned = rule_score.model_copy(deep=True)
        judge_name = judge_score.main_score_name
        if judge_name is None or judge_name in aligned.value:
            return aligned

        identity = canonicalize_producer_identity(judge_name, None)
        alias = next((name for name in aligned.value if canonicalize_producer_identity(name, None) == identity), None)
        if alias is None:
            return aligned

        aligned.value = {judge_name if name == alias else name: value for name, value in aligned.value.items()}
        if aligned.main_score_name == alias:
            aligned.main_score_name = judge_name
        return aligned

    def _align_recovered_judge_metrics(self, rule_score: Score, judge_score: Score) -> Score:
        """Keep aliases on the rule metric's raw key so aggregation combines samples."""
        metric_keys = {canonicalize_producer_identity(name, None): name for name in rule_score.value}
        for metric in self._benchmark_meta.metric_list:
            name = metric if isinstance(metric, str) else next(iter(metric))
            metric_keys.setdefault(canonicalize_producer_identity(name, None), name)

        aligned = judge_score.model_copy(deep=True)
        aligned.value = {}
        for name, value in judge_score.value.items():
            key = metric_keys.get(canonicalize_producer_identity(name, None), name)
            aligned.value[key] = max(aligned.value[key], value) if key in aligned.value else value
        if judge_score.main_score_name is not None:
            aligned.main_score_name = metric_keys.get(
                canonicalize_producer_identity(judge_score.main_score_name, None), judge_score.main_score_name
            )
        return aligned
