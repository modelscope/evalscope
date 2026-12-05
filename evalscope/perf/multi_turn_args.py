"""MultiTurnArgs: Pydantic model for multi-turn conversation benchmark parameters."""

import random
from typing import List, Union

from pydantic import BaseModel, ConfigDict, field_validator

# Type alias: either an int or a [min, max] range for uniform sampling.
IntOrRange = Union[int, List[int]]


def _sample_int_or_range(v: IntOrRange) -> int:
    """Return a uniformly sampled int from a [min, max] range, or the value itself."""
    if isinstance(v, list):
        return random.randint(v[0], v[1])
    return v


def _get_range_upper(v: IntOrRange) -> int:
    """Return the upper bound of an IntOrRange (upper element of list, or the int itself)."""
    return v[1] if isinstance(v, list) else v


class MultiTurnArgs(BaseModel):
    """Parameters for multi-turn conversation datasets and benchmark runners.

    Note: ``min_turns`` and ``max_turns`` are top-level ``Arguments`` fields
    (``--min-turns`` / ``--max-turns``).  For ``swe_smith`` live construction
    the per-conversation turn count is sampled from ``[min_turns, max_turns]``
    using these token-length parameters to fill each turn.
    """

    # Token-length controls
    first_turn_length: IntOrRange = 65000
    """Target token count for the first user turn.

    Accepts an int or a ``[min, max]`` list for uniform sampling on each call to
    :meth:`sample_params`.
    """

    subsequent_turn_length: IntOrRange = 500
    """Target token increment per subsequent turn.

    Accepts an int or a ``[min, max]`` list for uniform sampling on each call to
    :meth:`sample_params`.
    """

    # Misc
    chars_per_token: float = 3.0
    """Estimated characters per token used for pre-filtering when no tokenizer is available."""

    num_workers: int = 4
    """Deprecated. Use top-level ``--num-workers`` for live dataset construction workers."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    @field_validator('first_turn_length', 'subsequent_turn_length', mode='after')
    @classmethod
    def _validate_int_or_range(cls, v: IntOrRange) -> IntOrRange:
        if isinstance(v, list):
            if len(v) != 2:
                raise ValueError(f'IntOrRange list must have exactly 2 elements [min, max], got {v}')
            if v[0] > v[1]:
                raise ValueError(f'IntOrRange list min must be <= max, got {v}')
            if v[0] < 0:
                raise ValueError(f'IntOrRange list values must be >= 0, got {v}')
        elif v < 0:
            # Scalar form must satisfy the same non-negative bound as the range
            # form.  A negative value here silently makes the live-construction
            # pre-filter (``min_tokens_estimate * chars_per_token``) non-positive,
            # so every trajectory passes and the filter is disabled.
            raise ValueError(f'IntOrRange int must be >= 0, got {v}')
        return v

    @field_validator('chars_per_token', mode='after')
    @classmethod
    def _validate_chars_per_token(cls, v: float) -> float:
        if v <= 0:
            # The pre-filter multiplies token estimates by this factor; a
            # non-positive value collapses the minimum character threshold to
            # ``<= 0`` and disables filtering entirely.
            raise ValueError(f'multi_turn_args.chars_per_token must be > 0, got {v}')
        return v

    @field_validator('num_workers', mode='after')
    @classmethod
    def _validate_num_workers(cls, v: int) -> int:
        if v < 0:
            raise ValueError('multi_turn_args.num_workers must be >= 0')
        return v

    def sample_params(self) -> dict:
        """Return a concrete parameter dict, sampling IntOrRange fields.

        Each call independently samples ``first_turn_length`` and
        ``subsequent_turn_length`` when they are ranges.

        Returns:
            Dictionary with concrete int values for multi-turn construction.
        """
        return {
            'first_turn_length': _sample_int_or_range(self.first_turn_length),
            'subsequent_turn_length': _sample_int_or_range(self.subsequent_turn_length),
            'chars_per_token': self.chars_per_token,
            'num_workers': self.num_workers,
        }
