from evalscope.metrics.audio.metrics import WER


def test_wer_counts_insertions_for_empty_references() -> None:
    scores = WER().apply(predictions=['', 'extra words', 'hello'], references=['', '', 'hello world'])
    assert scores == [0.0, 2.0, 0.5]
