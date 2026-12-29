from evalscope.metrics.nlp.metrics import SemScore


def test_sem_score_preserves_entailment_direction() -> None:
    class DirectionalScorer:
        def score_all(self, refs: list[str], hyps: list[str]) -> list[float]:
            # A specific reference entails a more general hypothesis, but not vice versa.
            return [float(ref == 'a dog runs' and hyp == 'an animal runs') for ref, hyp in zip(refs, hyps)]

    class LocalSemScore(SemScore):
        def _init_once(self) -> None:
            self.scorer = DirectionalScorer()

    metric = LocalSemScore()
    assert metric.apply(['an animal runs', 'a dog runs'], ['a dog runs', 'an animal runs']) == [1.0, 0.0]
    assert metric('an animal runs', 'a dog runs') == 1.0
