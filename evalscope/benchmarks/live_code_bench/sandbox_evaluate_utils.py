import fractions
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


# Runs in the sandbox after the candidate's code. Encodes the return value as tagged JSON
# so the host can rebuild the same Python value and apply the local grader's comparison.
# Standard value types are kept (tuples, sets, int keys, mappings, Decimal, Fraction, numpy
# scalars); anything else is rejected rather than trusted through its own __eq__.
_SANDBOX_VALUE_ENCODER = """
import collections as _lcb_collections
import collections.abc as _lcb_abc
import decimal as _lcb_decimal
import fractions as _lcb_fractions


def _lcb_encode(value):
    if value is None or type(value) is bool:
        return value
    if type(value).__module__ == 'numpy' and getattr(value, 'ndim', None) == 0:
        return _lcb_encode(value.item())
    if isinstance(value, int):
        return int.__int__(value)
    if isinstance(value, float):
        return {'f': float.__repr__(value)}
    if isinstance(value, str):
        return str.__str__(value)
    if isinstance(value, _lcb_collections.UserString):
        return _lcb_encode(value.data)
    if isinstance(value, complex):
        return {'c': [float.__repr__(value.real), float.__repr__(value.imag)]}
    if isinstance(value, _lcb_decimal.Decimal) and not value.is_finite():
        return {'f': repr(float(value))}
    if isinstance(value, (_lcb_decimal.Decimal, _lcb_fractions.Fraction)):
        numerator, denominator = value.as_integer_ratio()
        return {'q': [numerator, denominator]}
    if isinstance(value, _lcb_abc.Mapping):
        return {'d': [[_lcb_encode(k), _lcb_encode(v)] for k, v in value.items()]}
    if isinstance(value, tuple):
        return {'t': [_lcb_encode(v) for v in value]}
    if isinstance(value, (list, _lcb_collections.UserList)):
        return {'l': [_lcb_encode(v) for v in value]}
    if isinstance(value, frozenset):
        return {'fs': [_lcb_encode(v) for v in value]}
    if isinstance(value, set):
        return {'s': [_lcb_encode(v) for v in value]}
    raise TypeError('unsupported return type ' + type(value).__name__)
"""


def _decode_sandbox_value(value):
    """Rebuild a value encoded by `_lcb_encode`."""
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if not isinstance(value, dict) or len(value) != 1:
        raise ValueError(f'malformed value: {value!r}')
    ((tag, item),) = value.items()
    if tag == 'f':
        return float(item)
    if tag == 'c':
        return complex(float(item[0]), float(item[1]))
    if tag == 'q':
        return fractions.Fraction(int(item[0]), int(item[1]))
    if tag == 'd':
        return {_decode_sandbox_value(k): _decode_sandbox_value(v) for k, v in item}
    if tag == 't':
        return tuple(_decode_sandbox_value(v) for v in item)
    if tag == 'l':
        return [_decode_sandbox_value(v) for v in item]
    if tag == 'fs':
        return frozenset(_decode_sandbox_value(v) for v in item)
    if tag == 's':
        return {_decode_sandbox_value(v) for v in item}
    raise ValueError(f'unknown tag: {tag!r}')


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

{_SANDBOX_VALUE_ENCODER}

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

    try:
        _lcb_payload = _lcb_json_dumps({{'status': 'ok', 'value': _lcb_encode(result)}})
    except Exception as _lcb_e:
        _lcb_payload = _lcb_json_dumps({{'status': 'error', 'error': 'cannot encode return value: ' + str(_lcb_e)}})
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
                    try:
                        actual_result = _decode_sandbox_value(payload.get('value'))
                    except (ValueError, TypeError, IndexError, RecursionError) as e:
                        failed_cases.append(f'Test {i}: could not read the return value: {e}')
                        all_passed = False
                        break
                    if call_based_output_matches(actual_result, parsed_expected):
                        passed_count += 1
                    else:
                        failed_cases.append(f'Test {i}: expected {parsed_expected}, got {actual_result!r}')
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
