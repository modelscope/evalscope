"""Oracle history selection for grouped evidence in the released locomo10.json."""

from evalscope.benchmarks.locomo.utils import _build_history


def test_oracle_keeps_both_sessions_for_semicolon_separated_evidence() -> None:
    # Short excerpts from conv-26, qa[37].
    conversation = {
        'session_8': [
            {'dia_id': 'D8:5', 'speaker': 'Caroline', 'text': 'That cup is so cute.'},
            {'dia_id': 'D8:6', 'speaker': 'Melanie', 'text': 'We love painting together lately'},
        ],
        'session_9': [{'dia_id': 'D9:17', 'speaker': 'Melanie', 'text': 'Wow, Caroline!'}],
    }

    history = _build_history(conversation, ['D8:6; D9:17'], 'oracle_context')

    assert 'painting together' in history
    assert 'Wow, Caroline!' in history
    assert 'cup' not in history


def test_oracle_keeps_conversation_order_for_space_separated_evidence() -> None:
    # Short excerpts from conv-49, qa[31].
    conversation = {
        'session_4': [
            {'dia_id': 'D4:4', 'speaker': 'Evan', 'text': 'gym membership card'},
            {'dia_id': 'D4:6', 'speaker': 'Evan', 'text': 'dietary changes'},
        ],
        'session_9': [{'dia_id': 'D9:1', 'speaker': 'Sam', 'text': 'Exciting news'}],
    }

    history = _build_history(conversation, ['D9:1 D4:4 D4:6'], 'oracle_context')

    assert history.index('gym membership') < history.index('dietary changes') < history.index('Exciting news')
