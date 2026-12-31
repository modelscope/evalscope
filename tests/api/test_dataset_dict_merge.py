from evalscope.api.dataset import MemoryDataset, Sample
from evalscope.api.dataset.dataset import DatasetDict
from evalscope.api.metric import SampleScore, Score
from evalscope.metrics.aggregators.aggregators import MeanPassAtK


def _part(question: str) -> DatasetDict:
    dataset = MemoryDataset([Sample(input=question, subset_key='shared')])
    return DatasetDict.from_dataset(dataset, subset_list=['shared'], repeats=2)


def test_merged_subsets_count_both_questions_in_pass_at_k() -> None:
    first, second = _part('first'), _part('second')
    merged = DatasetDict.from_dataset_dicts([first, second])['shared']
    scores = [
        SampleScore(
            sample_id=sample.id, group_id=sample.group_id, generation_index=sample.id % 2,
            score=Score(value={'acc': float(sample.input == 'first')}),
        )
        for sample in merged
    ]
    pass_at_two = next(result for result in MeanPassAtK()(scores) if result.dimensions.get('k') == 2)
    assert (pass_at_two.num, pass_at_two.score) == (2, 0.5)
    assert [sample.input for sample in merged] == ['first', 'first', 'second', 'second']
    assert [sample.id for sample in merged] == [0, 1, 2, 3]
    assert [sample.group_id for sample in merged] == [0, 0, 1, 1]
    for source in [first, second]:
        assert [(sample.id, sample.group_id) for sample in source['shared']] == [(0, 0), (1, 0)]


def test_merging_unindexed_samples_keeps_each_question_separate() -> None:
    part = DatasetDict({'shared': MemoryDataset([Sample(input='a'), Sample(input='b')])})
    merged = DatasetDict.from_dataset_dicts([part, part])['shared']
    assert [(sample.id, sample.group_id) for sample in merged] == [(i, i) for i in range(4)]
    assert all(sample.id is None and sample.group_id is None for sample in part['shared'])


def test_disjoint_subsets_retain_custom_ids() -> None:
    source = {
        name: MemoryDataset([Sample(input=name, id=20, group_id=7)])
        for name in ('one', 'two')
    }
    result = DatasetDict.from_dataset_dicts([DatasetDict({key: value}) for key, value in source.items()])
    for name in source:
        assert (result[name][0].id, result[name][0].group_id) == (20, 7)
