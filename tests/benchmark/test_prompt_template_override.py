"""C-Eval, MaritimeBench, TruthfulQA and MMMLU format prompts with a prompt_template passed in dataset_args.

C-Eval and MaritimeBench declared their default template in BenchmarkMeta, but formatted prompts from the module
constant. TruthfulQA replaced the template in __init__, and MMMLU replaced it with the subset's language prompt, so a
prompt_template set through dataset_args was accepted and then ignored.
"""
import pytest

from evalscope.api.dataset import Sample
from evalscope.api.registry import get_benchmark
from evalscope.benchmarks.ceval.ceval_adapter import USER_PROMPT_TEMPLATE
from evalscope.benchmarks.maritime_bench.maritime_bench_adapter import MARITIME_PROMPT_TEMPLATE
from evalscope.benchmarks.mmmlu.prompt import LANGUAGE_PROMPT_MAP
from evalscope.config import TaskConfig
from evalscope.utils.multi_choices import MultipleChoiceTemplate

CEVAL_CUSTOM = 'Subject: {subject}\nQ: {question}\n{choices}\nReply with 答案：X'
MARITIME_CUSTOM = 'Q: {question}\n{choices}\nPut the option in [].'


def _adapter(name: str, **dataset_args):
    return get_benchmark(name, TaskConfig(model='mock', datasets=[name], dataset_args={name: dataset_args}))


def _ceval_sample() -> Sample:
    return Sample(input='1+1=?', choices=['1', '2', '3', '4'], target='B', metadata={'subject': 'computer_network'})


def _maritime_sample() -> Sample:
    return Sample(input='1+1=?', choices=['1', '2', '3', '4'], target='B')


@pytest.mark.parametrize(
    'name, template, sample, expected',
    [
        ('ceval', CEVAL_CUSTOM, _ceval_sample(), 'Subject: 计算机网络\nQ: 1+1=?\nA. 1\nB. 2\nC. 3\nD. 4\nReply with 答案：X'),
        ('maritime_bench', MARITIME_CUSTOM, _maritime_sample(), 'Q: 1+1=?\nA. 1\nB. 2\nC. 3\nD. 4\nPut the option in [].'),
    ],
)
def test_dataset_args_prompt_template_is_used(name, template, sample, expected):
    adapter = _adapter(name, prompt_template=template)
    assert adapter.prompt_template == template
    assert adapter.format_prompt_template(sample) == expected


@pytest.mark.parametrize(
    'name, default, sample',
    [('ceval', USER_PROMPT_TEMPLATE, _ceval_sample()), ('maritime_bench', MARITIME_PROMPT_TEMPLATE, _maritime_sample())],
)
def test_default_prompt_is_unchanged(name, default, sample):
    adapter = _adapter(name)
    assert adapter.prompt_template == default
    prompt = adapter.format_prompt_template(sample)
    assert prompt.startswith(default.split('{')[0])
    assert '1+1=?' in prompt and 'D. 4' in prompt


MC_CUSTOM = 'Q: {question}\n{choices}\nReply with one of {letters}.'


@pytest.mark.parametrize('multiple_correct', [False, True])
def test_truthful_qa_dataset_args_prompt_template_is_used(multiple_correct):
    adapter = _adapter('truthful_qa', prompt_template=MC_CUSTOM, extra_params={'multiple_correct': multiple_correct})
    sample = Sample(input='1+1=?', choices=['1', '2'], target=['B'])
    assert adapter.format_prompt_template(sample) == 'Q: 1+1=?\nA) 1\nB) 2\nReply with one of A,B.'


@pytest.mark.parametrize(
    'multiple_correct, default',
    [(False, MultipleChoiceTemplate.SINGLE_ANSWER), (True, MultipleChoiceTemplate.MULTIPLE_ANSWER)],
)
def test_truthful_qa_default_prompt_is_unchanged(multiple_correct, default):
    adapter = _adapter('truthful_qa', extra_params={'multiple_correct': multiple_correct})
    assert adapter.prompt_template == default


@pytest.mark.parametrize('language', ['ZH_CN', 'FR_FR'])
def test_mmmlu_dataset_args_prompt_template_is_used(language):
    adapter = _adapter('mmmlu', prompt_template=MC_CUSTOM)
    sample = Sample(input='1+1=?', choices=['1', '2', '3', '4'], target='B', metadata={'language': language})
    assert adapter.format_prompt_template(sample) == 'Q: 1+1=?\nA) 1\nB) 2\nC) 3\nD) 4\nReply with one of A,B,C,D.'


@pytest.mark.parametrize('language', ['ZH_CN', 'FR_FR'])
def test_mmmlu_dataset_args_default_template_is_used(language):
    """A configured template equal to the declared default is still used as given."""
    adapter = _adapter('mmmlu', prompt_template=MultipleChoiceTemplate.SINGLE_ANSWER_COT)
    sample = Sample(input='1+1=?', choices=['1', '2', '3', '4'], target='B', metadata={'language': language})
    prompt = adapter.format_prompt_template(sample)
    assert prompt.startswith(MultipleChoiceTemplate.SINGLE_ANSWER_COT.split('{')[0])


@pytest.mark.parametrize('dataset_args', [{}, {'prompt_template': None}])
@pytest.mark.parametrize('language', ['ZH_CN', 'FR_FR'])
def test_mmmlu_default_prompt_uses_subset_language(language, dataset_args):
    adapter = _adapter('mmmlu', **dataset_args)
    sample = Sample(input='1+1=?', choices=['1', '2', '3', '4'], target='B', metadata={'language': language})
    prompt = adapter.format_prompt_template(sample)
    assert prompt.startswith(LANGUAGE_PROMPT_MAP[language].split('{')[0])


GSM8K_CUSTOM = 'Q: {question}\nA:'


def _gsm8k_sample() -> Sample:
    return Sample(input='1+1=?', target='2', metadata={'reasoning': '1+1=2'})


def test_gsm8k_few_shot_prompt_uses_dataset_args_prompt_template():
    """GSM8K runs 4-shot by default, so a configured prompt_template must also shape few-shot prompts."""
    adapter = _adapter('gsm8k', prompt_template=GSM8K_CUSTOM)
    assert adapter.few_shot_num > 0
    prompt = adapter.format_fewshot_template(fewshot='EXAMPLES', sample=_gsm8k_sample())
    assert prompt.startswith('Here are some examples of how to solve similar problems:')
    assert prompt.endswith('EXAMPLES\n\nQ: 1+1=?\nA:')
    assert 'Please reason step by step' not in prompt


def test_gsm8k_few_shot_prompt_default_is_unchanged():
    from evalscope.benchmarks.gsm8k.gsm8k_adapter import FEWSHOT_TEMPLATE

    adapter = _adapter('gsm8k')
    assert adapter.few_shot_prompt_template == FEWSHOT_TEMPLATE
    prompt = adapter.format_fewshot_template(fewshot='EXAMPLES', sample=_gsm8k_sample())
    assert prompt == FEWSHOT_TEMPLATE.format(fewshot='EXAMPLES', question='1+1=?')


def test_explicit_few_shot_prompt_template_takes_precedence():
    adapter = _adapter(
        'gsm8k', prompt_template=GSM8K_CUSTOM, few_shot_prompt_template='Shots:\n{fewshot}\nNow: {question}'
    )
    prompt = adapter.format_fewshot_template(fewshot='EXAMPLES', sample=_gsm8k_sample())
    assert prompt == 'Shots:\nEXAMPLES\nNow: 1+1=?'
    assert adapter.format_prompt_template(_gsm8k_sample()) == 'Q: 1+1=?\nA:'


def test_gsm8k_few_shot_prompt_from_sample_uses_dataset_args_prompt_template():
    """The rendered few-shot request goes through process_sample_input like a normal run."""
    from evalscope.api.dataset import DatasetDict, MemoryDataset

    adapter = _adapter('gsm8k', prompt_template=GSM8K_CUSTOM, few_shot_num=1)
    demo = Sample(input='2+2=?', target='4', metadata={'reasoning': '2+2=4'})
    adapter.fewshot_dataset = DatasetDict({'main': MemoryDataset([demo])})
    prompt = adapter.process_sample_input(_gsm8k_sample(), subset='main')
    assert prompt.endswith('\n\nQ: 1+1=?\nA:')
    assert '2+2=?' in prompt
    assert 'Please reason step by step' not in prompt


@pytest.mark.parametrize(
    'name, dataset_args',
    [
        # Zero-shot runs never render the few-shot template.
        ('gsm8k', {'prompt_template': GSM8K_CUSTOM, 'few_shot_num': 0}),
        # MMLU-Pro and Drivelology build few-shot prompts without few_shot_prompt_template.
        ('mmlu_pro', {'prompt_template': 'Q: {question}\n{choices}\nANSWER: [LETTER] from {letters}'}),
        ('drivel_binary', {'prompt_template': 'Text: {question}', 'few_shot_num': 4}),
    ],
)
def test_unrendered_few_shot_template_keeps_its_evaluation_identity(name, dataset_args):
    from evalscope.api.registry import BENCHMARK_REGISTRY
    from evalscope.evaluation_versioning import ResolvedBenchmarkSpec

    config = TaskConfig(model='mock', datasets=[name], dataset_args={name: dataset_args})
    adapter = get_benchmark(name, config)
    spec = ResolvedBenchmarkSpec.from_meta(adapter.benchmark_meta, config)
    assert spec.few_shot_prompt_template == BENCHMARK_REGISTRY.get(name).few_shot_prompt_template
