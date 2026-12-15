import ast
import json
import secrets
from typing import TYPE_CHECKING, Dict, Optional, Tuple

from evalscope.utils.logger import get_logger

if TYPE_CHECKING:
    from evalscope.api.mixin.code_execution_sandbox_mixin import CodeExecutionSandboxMixin

logger = get_logger()


def evaluate_in_sandbox(
    adapter: 'CodeExecutionSandboxMixin',
    code: str,
    evaluation_sample: str,
    timeout: int = 6,
    debug: bool = False,
) -> Tuple[bool, Dict]:
    """
    Evaluate code in sandbox environment for Live Code Bench.

    Args:
        adapter: The adapter instance with sandbox capabilities
        code: The code to evaluate
        evaluation_sample: JSON string containing input/output test cases
        timeout: Timeout for execution
        debug: Whether to enable debug logging

    Returns:
        Tuple[bool, Dict]: (overall_pass, detailed_results)
    """
    try:
        # Parse the evaluation sample
        test_data = json.loads(evaluation_sample)
        inputs = test_data.get('inputs', [])
        outputs = test_data.get('outputs', [])
        fn_name = test_data.get('fn_name')

        if debug:
            logger.info(f'Evaluating code with {len(inputs)} test cases')
            logger.info(f'Function name: {fn_name}')

        # Determine if this is call-based or stdio-based
        if fn_name:
            # Call-based evaluation
            return _evaluate_call_based_in_sandbox(adapter, code, inputs, outputs, fn_name, timeout, debug)
        else:
            # Standard input/output evaluation
            return _evaluate_stdio_in_sandbox(adapter, code, inputs, outputs, timeout, debug)

    except Exception as e:
        if debug:
            logger.error(f'Sandbox evaluation error: {str(e)}')
        return False, {'error': str(e), 'total_tests': 0, 'passed_tests': 0}


def _parse_expected_output(expected_output):
    if isinstance(expected_output, str):
        try:
            return json.loads(expected_output)
        except Exception:
            return expected_output
    return expected_output


def _extract_sandbox_payload(output: str, sentinel: str) -> Optional[Dict]:
    for line in reversed(output.splitlines()):
        if line.startswith(sentinel):
            try:
                payload = json.loads(line[len(sentinel) :])
            except ValueError:
                return None
            return payload if isinstance(payload, dict) else None
    return None


def _evaluate_call_based_in_sandbox(
    adapter: 'CodeExecutionSandboxMixin',
    code: str,
    inputs: list,
    outputs: list,
    fn_name: str,
    timeout: int,
    debug: bool,
) -> Tuple[bool, Dict]:
    """Evaluate call-based problems in sandbox."""
    from .testing_util import call_based_output_matches

    try:
        all_passed = True
        passed_count = 0
        failed_cases = []

        for i, (test_input, expected_output) in enumerate(zip(inputs, outputs)):
            sentinel = f'__EVALSCOPE_LCB_RESULT_{secrets.token_hex(16)}__:'
            parsed_expected = _parse_expected_output(expected_output)

            # Prepare individual test code for each test case.
            # Keep expected_output on the host and frame the return value with a
            # per-call sentinel so candidate code cannot spoof TEST_PASSED or __eq__.
            test_code = f"""
import json
import sys
from typing import TYPE_CHECKING, Dict, List, Tuple, Set, Sequence, Mapping
import ast

_lcb_stdout = sys.stdout
_lcb_json_dumps = json.dumps
_lcb_json_loads = json.loads

#Convert multi-type string to list with original data type
def parse_mixed_data(data_string):
    lines = data_string.strip().split('\\n')
    result = []

    for line in lines:
        if line.strip():  # skip empty line
            try:
                parsed_value = _lcb_json_loads(line.strip())
                result.append(parsed_value)
            except (ValueError, SyntaxError):
                result.append(line.strip()) # Keep as string if parse failed

    return result

# User's code
{code}

# Test execution for single test case
try:
    test_input = {repr(test_input)}

    if 'class Solution' in {code!r}:
        # LeetCode style
        solution = Solution()
        method = getattr(solution, '{fn_name}')
    else:
        # Function is directly available
        method = {fn_name}

    # Parse input if it's JSON string
    parse_multi_type = False
    if isinstance(test_input, str):
        try:
            if test_input.find("\\n") > -1:
                test_input = parse_mixed_data(test_input)
                parse_multi_type = True
            else:
                test_input = _lcb_json_loads(test_input)
        except:
            pass  # Keep as string if not valid JSON

    # Call the method
    if parse_multi_type:
        result = method(*test_input)
    else:
        result = method(test_input)

    # Send repr() so the host sees tuples, sets and int keys as they are; the host
    # rebuilds it with ast.literal_eval and applies the local grader's comparison.
    # numpy scalars become plain Python numbers, which compare the same way.
    def _lcb_plain(value):
        if type(value).__module__ == 'numpy' and getattr(value, 'ndim', None) == 0:
            return value.item()
        if type(value) in (list, tuple, set, frozenset):
            return type(value)(_lcb_plain(v) for v in value)
        if type(value) is dict:
            return {{_lcb_plain(k): _lcb_plain(v) for k, v in value.items()}}
        return value

    try:
        _lcb_payload = _lcb_json_dumps({{'status': 'ok', 'repr': repr(_lcb_plain(result))}})
    except Exception as _lcb_e:
        _lcb_payload = _lcb_json_dumps({{'status': 'error', 'error': 'repr() failed: ' + str(_lcb_e)}})
    _lcb_stdout.write('\\n' + {sentinel!r} + _lcb_payload + '\\n')
    _lcb_stdout.flush()

except Exception as e:
    _lcb_payload = _lcb_json_dumps({{'status': 'error', 'error': str(e)}})
    _lcb_stdout.write('\\n' + {sentinel!r} + _lcb_payload + '\\n')
    _lcb_stdout.flush()
    import traceback
    traceback.print_exc()
"""

            # Execute in sandbox
            result = adapter.execute_code_in_sandbox(code=test_code, timeout=timeout, language='python')

            if debug:
                logger.info(f'Test case {i} execution result: {result}')

            # Check if execution was successful and test passed
            if result.get('status') == 'success':
                output = result.get('output', '')
                payload = _extract_sandbox_payload(output, sentinel)
                if payload is None:
                    failed_cases.append(f'Test {i}: Missing evaluation result in output. Result: {result}')
                    all_passed = False
                    break

                status = payload.get('status')
                if status == 'ok':
                    result_repr = payload.get('repr')
                    try:
                        actual_result = ast.literal_eval(result_repr)
                    except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError):
                        # Not a plain literal (e.g. a custom object): it cannot equal the JSON expected value
                        failed_cases.append(f'Test {i}: expected {parsed_expected}, got {result_repr}')
                        all_passed = False
                        break
                    if call_based_output_matches(actual_result, parsed_expected):
                        passed_count += 1
                    else:
                        failed_cases.append(f'Test {i}: expected {parsed_expected}, got {result_repr}')
                        all_passed = False
                        break
                elif status == 'error':
                    failed_cases.append(f'Test {i}: EXECUTION_ERROR: {payload.get("error", "")}')
                    all_passed = False
                    break
                else:
                    failed_cases.append(f'Test {i}: Unknown error in output. Result: {result}')
                    all_passed = False
                    break
            else:
                failed_cases.append(f'Test {i}: Sandbox execution failed - Result: {result}')
                all_passed = False
                break

        detailed_results = {'total_tests': len(inputs), 'passed_tests': passed_count, 'failed_cases': failed_cases}

        return all_passed, detailed_results

    except Exception as e:
        if debug:
            logger.error(f'Call-based evaluation error: {str(e)}')
        return False, {'error': str(e), 'total_tests': len(inputs), 'passed_tests': 0}


def _stdio_outputs_match(actual: str, expected: str) -> bool:
    """Line-by-line comparison of `testing_util.grade_stdio`: strip each line, then compare numbers as Decimals."""
    from .testing_util import convert_line_to_decimals, get_stripped_lines

    actual_lines, expected_lines = get_stripped_lines(actual), get_stripped_lines(expected)
    if len(actual_lines) != len(expected_lines):
        return False
    for actual_line, expected_line in zip(actual_lines, expected_lines):
        if actual_line == expected_line:
            continue
        ok_actual, actual_numbers = convert_line_to_decimals(actual_line)
        ok_expected, expected_numbers = convert_line_to_decimals(expected_line)
        if not (ok_actual and ok_expected and actual_numbers == expected_numbers):
            return False
    return True


def _evaluate_stdio_in_sandbox(
    adapter: 'CodeExecutionSandboxMixin', code: str, inputs: list, outputs: list, timeout: int, debug: bool
) -> Tuple[bool, Dict]:
    """Evaluate stdio-based problems in sandbox."""
    try:
        all_passed = True
        passed_count = 0
        failed_cases = []

        for i, (test_input, expected_output) in enumerate(zip(inputs, outputs)):
            test_input_literal = repr(test_input)
            test_code = f"""
import io
import sys

# Redirect stdin
sys.stdin = io.TextIOWrapper(io.BytesIO({test_input_literal}.encode('utf-8')), encoding='utf-8')

# User's code
{code}
"""

            # Execute in sandbox
            result = adapter.execute_code_in_sandbox(code=test_code, timeout=timeout, language='python')

            if result.get('status') != 'success':
                if debug:
                    logger.error(f'Test case {i} execution failed: {result}')
                failed_cases.append(f'Test {i}: Execution error - Result: {result}')
                all_passed = False
                break

            # Compare output the way the local grader (`testing_util.grade_stdio`) does
            actual_output = result.get('output', '').strip()
            expected_output = expected_output.strip()

            if _stdio_outputs_match(actual_output, expected_output):
                passed_count += 1
            else:
                if debug:
                    logger.info(f"Test case {i} failed: expected '{expected_output}', got '{actual_output}'")
                failed_cases.append(f"Test {i}: Expected '{expected_output}', got '{actual_output}'")
                all_passed = False
                break

        detailed_results = {'total_tests': len(inputs), 'passed_tests': passed_count, 'failed_cases': failed_cases}

        return all_passed, detailed_results

    except Exception as e:
        if debug:
            logger.error(f'Stdio evaluation error: {str(e)}')
        return False, {'error': str(e), 'total_tests': len(inputs), 'passed_tests': 0}
