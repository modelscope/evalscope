"""Offline LongMemEval retrieval-log prompt regressions."""

from typing import Any

import pytest

from evalscope.benchmarks.longmemeval.utils import build_generation_prompt


def _prompt(
    corpus_id: str, retriever: str, *, reverse: bool = False, user_only: bool = False
) -> tuple[str, dict[str, Any]]:
    sessions = [
        ('2024/01/01', 'answer_budget_1', 'original question', 'original response'),
        ('2024/01/02', 'answer_budget', 'later question', 'later response'),
    ]
    if reverse:
        sessions.reverse()
    entry = {
        'question_date': '2024/02/01',
        'question': 'What was the budget?',
        'haystack_dates': [s[0] for s in sessions],
        'haystack_session_ids': [s[1] for s in sessions],
        'haystack_sessions': [
            [{'role': 'user', 'content': question, 'has_answer': True}, {'role': 'assistant', 'content': response}]
            for _, _, question, response in sessions
        ],
        'retrieval_results': {'ranked_items': [{'corpus_id': corpus_id}]},
    }
    return build_generation_prompt(entry, 'retrieval_log', 1, 'json', user_only, 'direct', retriever)


@pytest.mark.parametrize('retriever,corpus_id', [
    ('flat-session', 'answer_budget_1'),
    ('flat-turn', 'answer_budget_1_1'),
])
def test_session_ids_cannot_be_shadowed_by_synthetic_turn_ids(retriever: str, corpus_id: str) -> None:
    prompt, metadata = _prompt(corpus_id, retriever)
    assert (prompt, metadata) == _prompt(corpus_id, retriever, reverse=True)
    assert metadata['retrieved_ids'] == [corpus_id]
    assert 'original question' in prompt and 'original response' in prompt
    assert '2024/01/01' in prompt and 'later question' not in prompt
    assert 'has_answer' not in prompt


def test_flat_session_does_not_expose_a_turn_as_a_session() -> None:
    prompt, metadata = _prompt('answer_budget_2', 'flat-session', user_only=True)
    assert metadata['retrieved_ids'] == []
    assert 'later response' not in prompt


def test_flat_turn_resolves_alias_and_one_based_turn_within_session() -> None:
    prompt, metadata = _prompt('noans_budget_1', 'flat-turn', user_only=True, reverse=True)
    assert metadata['retrieved_ids'] == ['answer_budget_1']
    assert 'later question' in prompt and 'later response' not in prompt
    assert 'original question' not in prompt
