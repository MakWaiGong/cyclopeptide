"""Shared numeric checks independent of search and scoring."""
from math import isfinite
from numbers import Real


def unit_interval(value, message):
    """Validate the original real value before converting it to a float.

    Conversion of a valid real value may round. TypeError from comparison or
    conversion of a custom Real is reported as ValueError; custom Real
    implementations are not treated as an input security boundary.
    """
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(message)
    try:
        if not 0 <= value <= 1:
            raise ValueError(message)
        value = float(value)
    except (TypeError, OverflowError, ValueError):
        raise ValueError(message) from None
    if not isfinite(value) or not 0 <= value <= 1:
        raise ValueError(message)
    return value
