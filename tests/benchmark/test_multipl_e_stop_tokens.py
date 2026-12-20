"""MultiPL-E stop tokens must trim the target function, not a helper written before it."""

import pytest

from evalscope.api.evaluator import TaskState
from evalscope.api.registry import get_benchmark
from evalscope.benchmarks.multipl_e.utils import build_full_code
from evalscope.config import TaskConfig

RUST_PROMPT = (
    '/// Return true if two numbers are closer than threshold.\n'
    'fn has_close_elements(numbers: Vec<f64>, threshold: f64) -> bool {\n'
)
RUST_TESTS = '}\n\nfn main() {\n    let candidate = has_close_elements;\n}\n'
RUST_HELPER = 'fn is_close(a: f64, b: f64, threshold: f64) -> bool {\n    (a - b).abs() < threshold\n}\n\n'
RUST_TARGET = (
    'fn has_close_elements(numbers: Vec<f64>, threshold: f64) -> bool {\n'
    '    numbers.windows(2).any(|w| is_close(w[0], w[1], threshold))'
)

# language, fence, stop tokens, prompt, tests, helper, unclosed target, closing text
CASES = {
    'rs': ('rust', ['\n}'], RUST_PROMPT, RUST_TESTS, RUST_HELPER, RUST_TARGET, '\n}'),
    'cpp': (
        'cpp',
        ['\n}'],
        '#include<assert.h>\n// Add two numbers.\nlong add(long x, long y) {\n',
        '}\nint main() {\n    auto candidate = add;\n}\n',
        'long twice(long x) {\n    return x * 2;\n}\n\n',
        'long add(long x, long y) {\n    return twice(x + y) / 2;',
        '\n}',
    ),
    'sh': (
        'bash',
        ['\n}'],
        '#!/bin/bash\n# $1 is an integer\nadd() {\n',
        '}\n\ncandidate() {\n    add "$@"\n}\n',
        'twice() {\n    echo $(( $1 * 2 ))\n}\n\n',
        'add() {\n    echo $(( $(twice $1) / 2 + $2 ))',
        '\n}',
    ),
    'cs': (
        'cs',
        ['\n    }\n'],
        'class Problem {\n    // Add two numbers.\n    public static long Add(long x, long y) {\n',
        '    }\n    public static void Main(string[] args) {\n    }\n}\n',
        'class Problem {\n    public static long Twice(long x) {\n        return x * 2;\n    }\n\n',
        '    public static long Add(long x, long y) {\n        return Twice(x + y) / 2;',
        '\n    }\n}',
    ),
    'scala': (
        'scala',
        ['\n    }\n'],
        'object Problem {\n    // Add two numbers.\n    def add(x : Long, y : Long) : Long = {\n',
        '    }\n    def main(args: Array[String]) = {\n    }\n\n}\n',
        'object Problem {\n    def twice(x : Long) : Long = {\n        x * 2\n    }\n\n',
        '    def add(x : Long, y : Long) : Long = {\n        twice(x + y) / 2',
        '\n    }\n}',
    ),
    'swift': (
        'swift',
        ['\n}'],
        '/// Add two numbers.\nfunc add(x: Int, y: Int) -> Int {\n',
        '}\n\nassert(add(x: 1, y: 2) == 3)\n',
        'func twice(_ x: Int) -> Int {\n    return x * 2\n}\n\n',
        'func add(x: Int, y: Int) -> Int {\n    return twice(x + y) / 2',
        '\n}',
    ),
}


def _extract(benchmark: str, language: str, stop_tokens: list, prompt: str, tests: str, prediction: str) -> str:
    adapter = get_benchmark(benchmark, TaskConfig(model='mock', datasets=[benchmark]))
    record = {'name': 'case', 'language': language, 'prompt': prompt, 'tests': tests, 'stop_tokens': stop_tokens}
    sample = adapter.record_to_sample(record)
    return adapter.extract_answer(prediction, TaskState(model='mock', sample=sample))


def _solution_part(full_code: str, tests: str) -> str:
    assert full_code.endswith(f'\n{tests}')
    return full_code[: -len(tests) - 1]


@pytest.mark.parametrize('benchmark', ['multiple_humaneval', 'multiple_mbpp'])
@pytest.mark.parametrize('language', list(CASES))
def test_helper_before_target_keeps_target(benchmark: str, language: str) -> None:
    fence, stop_tokens, prompt, tests, helper, target, closing = CASES[language]
    prediction = f'```{fence}\n{helper}{target}{closing}\n```'

    full_code = _extract(benchmark, language, stop_tokens, prompt, tests, prediction)

    assert _solution_part(full_code, tests).endswith(f'{helper}{target}')


def test_target_then_main_still_drops_main() -> None:
    prediction = f'```rust\n{RUST_TARGET}\n}}\n\nfn main() {{\n    println!("hi");\n}}\n```'

    full_code = _extract('multiple_humaneval', 'rs', ['\n}'], RUST_PROMPT, RUST_TESTS, prediction)

    solution = _solution_part(full_code, RUST_TESTS)
    assert solution.endswith(RUST_TARGET)
    assert 'println' not in solution


def test_target_with_other_prefix_is_found_by_name() -> None:
    target = 'pub ' + RUST_TARGET
    prediction = f'```rust\n{RUST_HELPER}{target}\n}}\n```'

    full_code = _extract('multiple_humaneval', 'rs', ['\n}'], RUST_PROMPT, RUST_TESTS, prediction)

    assert _solution_part(full_code, RUST_TESTS).endswith(f'{RUST_HELPER}{target}')


@pytest.mark.parametrize('language', list(CASES))
def test_single_function_assembly_is_unchanged(language: str) -> None:
    fence, stop_tokens, prompt, tests, _, target, closing = CASES[language]
    prediction = f'```{fence}\n{target}{closing}\n```'

    with_prompt = build_full_code(prediction, language, stop_tokens, tests, prompt=prompt)

    assert with_prompt == build_full_code(prediction, language, stop_tokens, tests)


def test_without_prompt_keeps_previous_trimming() -> None:
    prediction = f'```rust\n{RUST_HELPER}{RUST_TARGET}\n}}\n```'

    full_code = build_full_code(prediction, 'rs', ['\n}'], RUST_TESTS)

    assert _solution_part(full_code, RUST_TESTS).endswith('(a - b).abs() < threshold')
