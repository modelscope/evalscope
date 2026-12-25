"""C# MultiPL-E solutions receive the namespaces that the official tests need."""

import pytest

from evalscope.api.evaluator import TaskState
from evalscope.api.registry import get_benchmark
from evalscope.config import TaskConfig

RECORD = {
    'name': 'add',
    'language': 'cs',
    'prompt': 'using System;\nusing System.Diagnostics;\nclass Problem {\n    public static long Add(long x, long y) {\n',
    'tests': '    }\n    public static void Main(string[] args) {\n    Debug.Assert(Add(2L, 3L) == 5L);\n    }\n\n}\n',
    'stop_tokens': ['\n    }\n'],
}
METHOD = 'class Problem {\n    public static long Add(long x, long y) {\n        return x + y;'


@pytest.mark.parametrize('benchmark', ['multiple_humaneval', 'multiple_mbpp'])
@pytest.mark.parametrize('usings', ['', 'using System;\n\n'], ids=['no-usings', 'only-used-namespaces'])
def test_solution_without_the_diagnostics_namespace_can_run_the_tests(benchmark: str, usings: str) -> None:
    adapter = get_benchmark(benchmark, TaskConfig(model='mock', datasets=[benchmark], sandbox={'enabled': True}))
    state = TaskState(model='mock', sample=adapter.record_to_sample(RECORD))
    prediction = f'```csharp\n{usings}{METHOD}\n    }}\n}}\n```'

    code = adapter.extract_answer(prediction, state)

    header, solution = code.split(METHOD)
    # Debug.Assert in the official tests is declared in System.Diagnostics.
    assert 'using System.Diagnostics;' in header.splitlines()
    assert solution.strip() == RECORD['tests'].strip()
