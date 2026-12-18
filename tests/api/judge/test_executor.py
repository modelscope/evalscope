"""JudgeExecutor tests use a scripted transport and never call a provider."""
from types import SimpleNamespace
from typing import Any, List, Literal, Optional, Sequence

import pytest
from pydantic import BaseModel

from evalscope.api.judge import (
    CaseVerdict,
    JudgeCase,
    JudgeContext,
    JudgeDefinition,
    JudgeExecutor,
    JudgeExecutorConfig,
    JudgeObservation,
    JudgeRequest,
    JudgeReview,
    OutputContract,
    PairwiseOutcome,
    PairwisePlacementOutcome,
    Placement,
    ReducedVerdict,
)
from evalscope.api.judge.aggregation import judge_disagreement
from evalscope.api.messages import ChatMessageUser, ContentText
from evalscope.api.metric import Score
from evalscope.api.model import ModelOutput
from evalscope.constants import ScoreStatus

YES_REPLY = '{"verdict": "yes"}'
NO_REPLY = '{"verdict": "no"}'


class Verdict(BaseModel):
    verdict: Literal['yes', 'no']


class Grade(BaseModel):
    verdict: Literal['x', 'y', 'z', 'both']


GRADE_SCORES = {
    'x': {'x': 1.0, 'y': 0.0, 'z': 0.0},
    'y': {'x': 0.0, 'y': 1.0, 'z': 0.0},
    'z': {'x': 0.0, 'y': 0.0, 'z': 1.0},
}
YES_NO = OutputContract(schema_model=Verdict)
TEST_CONTEXT = SimpleNamespace(filtered_prediction='', original_prediction='')


class ScriptedJudge:
    def __init__(self, responses: Sequence[Any], judge_id: str = 'scripted-judge') -> None:
        self.responses = list(responses)
        self.judge_id = judge_id
        self.model_id = judge_id
        self.calls: List[List[Any]] = []

    def generate(self, messages: List[Any]) -> ModelOutput:
        self.calls.append(messages)
        response = self.responses[min(len(self.calls) - 1, len(self.responses) - 1)]
        if isinstance(response, Exception):
            raise response
        if isinstance(response, ModelOutput):
            return response
        return ModelOutput.from_content(model=self.model_id, content=[ContentText(text=response)])


class SimpleAdapter(JudgeDefinition):
    def __init__(self, fallback: Optional[float] = None) -> None:
        self.fallback_value = fallback
        super().__init__(
            cases=self._cases(),
            request=self._request,
            reduce=self._reduce,
            fallback=self._fallback,
            main_score_name='acc',
            finalize=self._finalize,
        )

    def _cases(self) -> List[JudgeCase]:
        return [JudgeCase(case_id='only', output_contract=YES_NO)]

    def _request(self, case, placement, completed_cases, context) -> JudgeRequest:
        return JudgeRequest(messages=[ChatMessageUser(content=f'{case.case_id}/{placement.value}')])

    def _fallback(self, case, context) -> Optional[CaseVerdict]:
        if self.fallback_value is None:
            return None
        return CaseVerdict(case_id=case.case_id, value=Verdict(verdict='yes' if self.fallback_value else 'no'))

    def _reduce(self, case_verdicts, context) -> ReducedVerdict:
        return ReducedVerdict(value={'acc': float(case_verdicts[0].value.verdict == 'yes')})

    def _finalize(self, score: Score, review: JudgeReview, context) -> Score:
        score.main_score_name = 'acc'
        return score


class PairwiseAdapter(SimpleAdapter):
    def __init__(self, fallback: Optional[float] = None) -> None:
        super().__init__(fallback)
        self.main_score_name = 'win_rate'

    def _reduce(self, case_verdicts, context) -> ReducedVerdict:
        result = case_verdicts[0].value.verdict
        outcome = PairwiseOutcome(metric_name='win_rate', result=result)
        return ReducedVerdict(value={'win_rate': outcome.score}, outcome=outcome)

    def _finalize(self, score: Score, review: JudgeReview, context) -> Score:
        score.main_score_name = 'win_rate'
        return score


def make_executor(responses: Sequence[Any], **config: Any):
    judge = ScriptedJudge(responses)
    return JudgeExecutor([judge], JudgeExecutorConfig(**config)), judge


def test_executor_rejects_an_impossible_judge_quorum():
    with pytest.raises(ValueError, match='cannot exceed'):
        JudgeExecutor([ScriptedJudge([YES_REPLY])], JudgeExecutorConfig(min_valid_judges=2))


def test_single_request_parses_and_persists_full_io():
    executor, judge = make_executor([YES_REPLY])

    review = executor.execute(SimpleAdapter(), {})

    assert review.status is ScoreStatus.SUCCESS
    assert review.value == {'acc': 1.0}
    assert judge.calls[0][0].content == 'only/original'
    attempt = review.attempts[0]
    assert attempt.messages == judge.calls[0]
    assert attempt.model_output.completion == YES_REPLY
    assert attempt.raw_response == YES_REPLY


@pytest.mark.parametrize('reply', [
    'not JSON',
    f'```json\n{YES_REPLY}\n```',
    f'<think>The answer matches.</think>\n{YES_REPLY}',
    f'Final verdict: {YES_REPLY}',
    f'{{broken: {YES_REPLY}}}',
    f'{YES_REPLY}\n{NO_REPLY}',
])
def test_parse_failure_is_one_call_without_automatic_correction(reply: str) -> None:
    executor, judge = make_executor([reply, YES_REPLY])

    review = executor.execute(SimpleAdapter(), {})

    assert len(judge.calls) == 1
    assert review.status is ScoreStatus.EXCLUDED
    assert review.value == {}
    assert review.failure_counts == {'parse_error': 1}
    assert review.attempts[0].raw_response == reply
    assert review.attempts[0].parsed_value is None


def test_transport_failure_is_typed_and_not_retried_by_executor():
    executor, judge = make_executor([ConnectionError('offline')])

    review = executor.execute(SimpleAdapter(), {})

    assert len(judge.calls) == 1
    assert review.status is ScoreStatus.EXCLUDED
    assert review.failure_counts == {'transport_error': 1}
    assert review.attempts[0].error.startswith('ConnectionError:')


def test_reasoning_separated_by_the_model_layer_does_not_invalidate_final_json() -> None:
    output = ModelOutput.from_content('judge', f'<think>The answer matches.</think>\n{YES_REPLY}')
    executor, _ = make_executor([output])

    review = executor.execute(SimpleAdapter(), {})

    assert review.status is ScoreStatus.SUCCESS
    assert review.value == {'acc': 1.0}
    assert review.attempts[0].raw_response.strip() == YES_REPLY


def test_atomic_swap_excludes_a_half_completed_pair():
    executor, _ = make_executor([YES_REPLY, 'not JSON'], position_swap=True)

    review = executor.execute(SimpleAdapter(), {})

    assert review.status is ScoreStatus.EXCLUDED
    assert review.value == {}


def test_fallback_is_usable_but_degraded():
    executor, _ = make_executor([ConnectionError('offline')])

    review = executor.execute(SimpleAdapter(fallback=1.0), {})

    assert review.status is ScoreStatus.DEGRADED
    assert review.value == {'acc': 1.0}
    assert review.valid_observations == []
    assert len(review.fallback_observations) == 1


def test_fallback_does_not_satisfy_judge_quorum():
    executor = JudgeExecutor(
        [ScriptedJudge([ConnectionError('offline')], 'judge-a'), ScriptedJudge([ConnectionError('offline')], 'judge-b')],
        JudgeExecutorConfig(min_valid_judges=2),
    )

    review = executor.execute(SimpleAdapter(fallback=1.0), {})

    assert review.status is ScoreStatus.DEGRADED
    assert review.value == {'acc': 1.0}
    assert review.valid_observations == []
    assert len(review.fallback_observations) == 2


def test_fallback_applies_consistently_when_partial_judges_miss_quorum():
    executor = JudgeExecutor(
        [ScriptedJudge([YES_REPLY], 'judge-a'), ScriptedJudge(['not JSON'], 'judge-b')],
        JudgeExecutorConfig(min_valid_judges=2),
    )

    review = executor.execute(SimpleAdapter(fallback=0.0), {})

    assert review.status is ScoreStatus.DEGRADED
    assert review.value == {'acc': 0.0}
    assert len(review.valid_observations) == 1
    assert len(review.fallback_observations) == 1


def test_swap_never_uses_a_one_sided_fallback():
    executor, judge = make_executor([ConnectionError('offline')], position_swap=True)

    review = executor.execute(SimpleAdapter(fallback=1.0), {})

    assert review.status is ScoreStatus.EXCLUDED
    assert review.value == {}
    assert len(judge.calls) == 1


def test_empty_reducer_output_never_satisfies_judge_quorum():
    class EmptyAdapter(SimpleAdapter):
        def _reduce(self, case_verdicts, context) -> ReducedVerdict:
            return ReducedVerdict()

    executor = JudgeExecutor(
        [ScriptedJudge([YES_REPLY], 'judge-a'), ScriptedJudge([YES_REPLY], 'judge-b')],
        JudgeExecutorConfig(min_valid_judges=2),
    )

    review = executor.execute(EmptyAdapter(), {})

    assert review.status is ScoreStatus.EXCLUDED
    assert review.value == {}


def test_metrics_without_individual_quorum_are_excluded():
    class DisjointMetricAdapter(SimpleAdapter):
        def _reduce(self, case_verdicts, context) -> ReducedVerdict:
            return ReducedVerdict(
                value={'yes': 1.0} if case_verdicts[0].value.verdict == 'yes' else {'no': 1.0}
            )

    executor = JudgeExecutor(
        [ScriptedJudge([YES_REPLY], 'judge-a'), ScriptedJudge([NO_REPLY], 'judge-b')],
        JudgeExecutorConfig(min_valid_judges=2),
    )

    review = executor.execute(DisjointMetricAdapter(), {})

    assert review.status is ScoreStatus.EXCLUDED
    assert review.value == {}


def test_outcome_without_a_numeric_metric_is_not_a_usable_score():
    class OutcomeOnlyAdapter(SimpleAdapter):
        def _reduce(self, case_verdicts, context) -> ReducedVerdict:
            return ReducedVerdict(outcome=PairwiseOutcome(metric_name='win_rate', result='win'))

    executor = JudgeExecutor([ScriptedJudge([YES_REPLY])], JudgeExecutorConfig())

    review = executor.execute(OutcomeOnlyAdapter(), {})

    assert review.status is ScoreStatus.EXCLUDED
    assert review.valid_observations == []


def test_unresolved_metric_tie_does_not_discard_other_metrics():
    class PartialMetricAdapter(SimpleAdapter):
        def _reduce(self, case_verdicts, context) -> ReducedVerdict:
            verdict = case_verdicts[0].value.verdict
            if verdict == 'yes':
                return ReducedVerdict(value={'settled': 1.0, 'tied': 1.0})
            return ReducedVerdict(value={'settled': 1.0, 'tied': 0.0})

    class PrimaryAdapter(PartialMetricAdapter):
        def _reduce(self, case_verdicts, context) -> ReducedVerdict:
            return ReducedVerdict(value={'settled': 1.0})

    primary = ScriptedJudge([YES_REPLY], 'primary')
    executor = JudgeExecutor(
        [primary, ScriptedJudge([YES_REPLY], 'judge-a'), ScriptedJudge([NO_REPLY], 'judge-b')],
        JudgeExecutorConfig(aggregation='majority_vote'),
    )
    adapter = PartialMetricAdapter()
    original_reduce = adapter._reduce
    calls = 0

    def reduce_by_judge(case_verdicts, context):
        nonlocal calls
        calls += 1
        return PrimaryAdapter()._reduce(case_verdicts, context) if calls == 1 else original_reduce(
            case_verdicts, context
        )

    adapter.reduce = reduce_by_judge
    review = executor.execute(adapter, {})

    assert review.status is ScoreStatus.DEGRADED
    assert review.value == {'settled': 1.0}
    assert review.metadata['metrics_without_primary_tiebreak'] == ['tied']


@pytest.mark.parametrize(
    ('aggregation', 'expected'),
    [('mean', 0.5), ('median', 0.5), ('majority_vote', 1.0)],
)
def test_cross_judge_aggregation(aggregation, expected):
    executor = JudgeExecutor(
        [ScriptedJudge([YES_REPLY], 'primary'), ScriptedJudge([NO_REPLY], 'secondary')],
        JudgeExecutorConfig(aggregation=aggregation),
    )

    review = executor.execute(SimpleAdapter(), {})

    assert review.value == {'acc': expected}
    assert review.status is (ScoreStatus.DEGRADED if aggregation == 'majority_vote' else ScoreStatus.SUCCESS)


@pytest.mark.parametrize(('votes', 'winner', 'status', 'tiebreak'), [
    ('xxyyyzz', 'y', ScoreStatus.SUCCESS, False),
    ('zxy', 'z', ScoreStatus.DEGRADED, True),
    ('zxxyy', None, ScoreStatus.EXCLUDED, False),
    ('yxxyz', 'y', ScoreStatus.DEGRADED, True),
    ('?xy', None, ScoreStatus.EXCLUDED, False),
    ('?xyy', 'y', ScoreStatus.DEGRADED, False),
    ('?x', None, ScoreStatus.EXCLUDED, False),
    # Each judge gets one vote, even though pooling all the repeats would elect x.
    (['xxxxxxx', 'xxyyyzz', 'zzyyyxx'], 'y', ScoreStatus.SUCCESS, False),
])
def test_cross_judge_vote_keeps_exclusive_labels_together(votes, winner, status, tiebreak):
    definition = JudgeDefinition.labels(prompt='Grade', schema_model=Grade, scores=GRADE_SCORES)
    judges = [
        ScriptedJudge([f'{{"verdict": "{v}"}}' for v in group], str(i)) for i, group in enumerate(votes)
    ]
    config = JudgeExecutorConfig(aggregation='majority_vote', min_valid_judges=2, repeats=len(votes[0]))

    review = JudgeExecutor(judges, config).execute(definition, TEST_CONTEXT)

    assert review.status is status
    assert review.value == (GRADE_SCORES[winner] if winner else {})
    assert review.metadata.get('tie_broken_by_primary', False) is tiebreak


@pytest.mark.parametrize(('votes', 'winner'), [('zyxyx', 'y'), ('zxxyy', 'x')])
def test_repeat_grade_tie_uses_first_valid_vote_among_leaders(votes, winner):
    definition = JudgeDefinition.labels(prompt='Grade', schema_model=Grade, scores=GRADE_SCORES)
    replies = ['not JSON'] + [f'{{"verdict": "{v}"}}' for v in votes]
    executor, _ = make_executor(replies, repeats=len(replies), aggregation='majority_vote')

    review = executor.execute(definition, TEST_CONTEXT)

    assert review.status is ScoreStatus.DEGRADED
    assert review.value == GRADE_SCORES[winner]
    assert review.metadata['repeat_tie_broken_by_first_leader'] == {'scripted-judge': ['x', 'y']}
    assert 'repeat_tie_broken_by_first_observation' not in review.metadata


def test_repeat_ties_record_the_deciding_vote_for_each_judge():
    definition = JudgeDefinition.labels(prompt='Grade', schema_model=Grade, scores=GRADE_SCORES)
    judges = [
        ScriptedJudge([f'{{"verdict": "{v}"}}' for v in votes], name)
        for name, votes in [('primary', 'zxxyy'), ('second', 'yxxyz'), ('third', 'xxxxx')]
    ]
    config = JudgeExecutorConfig(aggregation='majority_vote', repeats=5)

    review = JudgeExecutor(judges, config).execute(definition, TEST_CONTEXT)

    assert review.value == GRADE_SCORES['x']
    assert review.status is ScoreStatus.DEGRADED
    assert review.metadata['repeat_tie_broken_by_first_leader'] == {'primary': ['x', 'y']}
    assert review.metadata['repeat_tie_broken_by_first_observation'] == {'second': ['x', 'y']}
    assert 'tie_broken_by_primary' not in review.metadata


def test_nonexclusive_label_metrics_still_vote_independently():
    scores = {**GRADE_SCORES, 'both': {'x': 1.0, 'y': 1.0, 'z': 0.0}}
    definition = JudgeDefinition.labels(prompt='Grade', schema_model=Grade, scores=scores)
    replies = [f'{{"verdict": "{v}"}}' for v in 'xyz']
    executor, _ = make_executor(replies, repeats=3, aggregation='majority_vote')

    review = executor.execute(definition, TEST_CONTEXT)

    assert review.status is ScoreStatus.SUCCESS
    assert review.value == {'x': 0.0, 'y': 0.0, 'z': 0.0}


def test_missing_repeat_degrades_without_scoring_it_as_zero():
    executor = JudgeExecutor(
        [ScriptedJudge([YES_REPLY, 'not JSON'], 'judge-a')],
        JudgeExecutorConfig(repeats=2),
    )

    review = executor.execute(SimpleAdapter(), {})

    assert review.value == {'acc': 1.0}
    assert review.status is ScoreStatus.DEGRADED
    assert review.disagreement['numeric']['all_observations']['acc']['range'] == 0.0


@pytest.mark.parametrize(
    ('responses', 'expected'),
    [([YES_REPLY, NO_REPLY], 1.0), ([NO_REPLY, YES_REPLY], 0.0)],
)
def test_repeat_majority_tie_uses_first_valid_observation_and_degrades(responses, expected):
    executor, _ = make_executor(responses, repeats=2, aggregation='majority_vote')

    review = executor.execute(SimpleAdapter(), {})

    assert review.value == {'acc': expected}
    assert review.status is ScoreStatus.DEGRADED
    assert review.metadata['repeat_tie_broken_by_first_observation'] == {'scripted-judge': ['acc']}


def test_pairwise_cross_judge_tie_uses_primary_semantic_result():
    class PairVerdict(BaseModel):
        verdict: Literal['win', 'loss']

    class Adapter(PairwiseAdapter):
        def _cases(self):
            return [JudgeCase(case_id='only', output_contract=OutputContract(schema_model=PairVerdict))]

    executor = JudgeExecutor(
        [ScriptedJudge(['{"verdict": "win"}'], 'primary'), ScriptedJudge(['{"verdict": "loss"}'], 'secondary')],
        JudgeExecutorConfig(aggregation='majority_vote'),
    )

    review = executor.execute(Adapter(), {})

    assert review.outcome.result == 'win'
    assert review.value['win_rate'] == 0.75
    assert review.status is ScoreStatus.DEGRADED
    assert review.metadata['tie_broken_by_primary'] is True


def test_pairwise_repeat_tie_becomes_a_semantic_draw():
    class PairVerdict(BaseModel):
        verdict: Literal['win', 'loss']

    class Adapter(PairwiseAdapter):
        def _cases(self):
            return [JudgeCase(case_id='only', output_contract=OutputContract(schema_model=PairVerdict))]

    executor = JudgeExecutor(
        [ScriptedJudge(['{"verdict": "win"}', '{"verdict": "loss"}'])],
        JudgeExecutorConfig(repeats=2, aggregation='majority_vote'),
    )

    review = executor.execute(Adapter(), {})

    assert review.outcome.result == 'tie'
    assert review.value['win_rate'] == 0.5
    assert review.status is ScoreStatus.SUCCESS


def test_pairwise_placements_are_aggregated_as_separate_games():
    class PairVerdict(BaseModel):
        verdict: Literal['win', 'loss']

    class Adapter(PairwiseAdapter):
        def _cases(self):
            return [JudgeCase(case_id='only', output_contract=OutputContract(schema_model=PairVerdict))]

        def _reduce(self, case_verdicts, context) -> ReducedVerdict:
            placements = {
                'original': PairwisePlacementOutcome(result='win', strength='strong'),
                'swapped': PairwisePlacementOutcome(result='loss'),
            }
            return ReducedVerdict(
                value={'win_rate': 0.5},
                outcome=PairwiseOutcome(metric_name='win_rate', result='tie', placements=placements),
            )

    executor = JudgeExecutor([ScriptedJudge(['{"verdict": "win"}', '{"verdict": "loss"}'])],
                             JudgeExecutorConfig(position_swap=True))

    review = executor.execute(Adapter(), {})

    assert review.outcome.result == 'tie'
    assert review.outcome.placements['original'].result == 'win'
    assert review.outcome.placements['original'].strength == 'strong'
    assert review.outcome.placements['swapped'].result == 'loss'


def test_display_metadata_comes_from_primary_first_valid_observation():
    class MetadataAdapter(SimpleAdapter):
        def _reduce(self, case_verdicts, context) -> ReducedVerdict:
            return ReducedVerdict(
                value={'acc': float(case_verdicts[0].value.verdict == 'yes')},
                metadata={'verdict': case_verdicts[0].value.verdict},
            )

    executor = JudgeExecutor(
        [ScriptedJudge([YES_REPLY], 'primary'), ScriptedJudge([NO_REPLY], 'secondary')],
        JudgeExecutorConfig(),
    )

    review = executor.execute(MetadataAdapter(), {})
    score = executor.build_score(MetadataAdapter(), review, TEST_CONTEXT)

    assert review.metadata == {'verdict': 'yes'}
    assert score.metadata['judge_observation_metadata'][1]['metadata'] == {'verdict': 'no'}


def test_minimum_valid_judges_excludes_when_quorum_is_not_met():
    executor = JudgeExecutor(
        [ScriptedJudge([YES_REPLY], 'judge-a'), ScriptedJudge(['not JSON'], 'judge-b')],
        JudgeExecutorConfig(min_valid_judges=2),
    )

    review = executor.execute(SimpleAdapter(), {})

    assert review.status is ScoreStatus.EXCLUDED
    assert review.value == {}


def test_build_score_never_turns_an_unavailable_review_into_zero():
    executor, _ = make_executor(['not JSON'])
    adapter = SimpleAdapter()

    score = executor.build_score(adapter, executor.execute(adapter, {}), TEST_CONTEXT)

    assert score.status is ScoreStatus.EXCLUDED
    assert score.value == {}
    assert score.metadata['judge_attempts'][0]['raw_response'] == 'not JSON'


@pytest.mark.parametrize(
    ('position_results', 'expected_consistency', 'expected_flips'),
    [
        ({'original': 'win'}, None, 0),
        ({'original': 'win', 'swapped': 'win'}, 1.0, 0),
        ({'original': 'win', 'swapped': 'loss'}, 0.0, 1),
    ],
)
def test_position_results_require_two_placements_for_consistency(
    position_results: dict[str, Literal['win', 'tie', 'loss']],
    expected_consistency: float | None,
    expected_flips: int,
) -> None:
    reduced = ReducedVerdict(value={'acc': 1.0}, position_results=position_results)
    observation = JudgeObservation(judge_id='judge', reduced=reduced)

    disagreement = judge_disagreement({'judge': [reduced.value]}, [observation])

    assert disagreement['position_consistency'] == expected_consistency
    assert disagreement['swap_flip_count'] == expected_flips
