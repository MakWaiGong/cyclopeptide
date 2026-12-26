"""Shared target and coordinate snapshot validation helpers.

These private helpers were moved here so target projection and the integration
bridges use the same validation without loading the optional PyTorch pipeline.
Their globals and traceback locations now belong to this module: monkeypatching
the former bridge-module globals is not equivalent to patching these helpers.
"""

from copy import deepcopy
from collections.abc import Mapping, Set
from dataclasses import fields
from numbers import Integral

from .core import _coordinates
from .typed_target import TargetBond, TypedTarget


def _lossless_coordinates(value, name):
    """Use the core's float coordinates only when every numeric value is exact."""
    if isinstance(value, (str, bytes, Mapping, Set)):
        raise ValueError(f'{name} must be an ordered nonempty N x 3 sequence')
    try:
        outer = iter(value)
        if outer is value:
            raise ValueError(f'{name} must be reusable, not a one-shot iterator')
        rows = []
        for row in outer:
            if isinstance(row, (str, bytes, Mapping, Set)):
                raise ValueError(f'{name} rows must be ordered sequences')
            row_iterator = iter(row)
            if row_iterator is row:
                raise ValueError(f'{name} rows must be reusable, not one-shot iterators')
            rows.append(tuple(row_iterator))
        rows = tuple(rows)
    except TypeError:
        raise ValueError(f'{name} must be a nonempty N x 3 sequence') from None
    normalized = _coordinates(rows, name)
    for source_row, float_row in zip(rows, normalized):
        for source, converted in zip(source_row, float_row):
            try:
                if isinstance(source, Integral):
                    numerator, denominator = int(source), 1
                else:
                    numerator, denominator = source.as_integer_ratio()
                    if not isinstance(numerator, Integral) or not isinstance(denominator, Integral):
                        raise ValueError
                    numerator, denominator = int(numerator), int(denominator)
                float_numerator, float_denominator = converted.as_integer_ratio()
                if (denominator <= 0 or
                        numerator * float_denominator != float_numerator * denominator):
                    raise ValueError
            except (AttributeError, TypeError, ValueError, OverflowError, ZeroDivisionError):
                raise ValueError(f'{name} must be exactly representable as binary64') from None
    return normalized


def _ordered(value, name):
    if type(value) not in (tuple, list):
        raise ValueError(f'{name} must be a tuple or list')
    return tuple(value)


def _target_snapshot(target):
    if type(target) is not TypedTarget:
        raise ValueError('target must be an exact TypedTarget')
    copied = deepcopy(target)
    values = {field.name: getattr(copied, field.name) for field in fields(TypedTarget)}
    values['coordinates'] = _lossless_coordinates(values['coordinates'], 'target coordinates')
    if values['bonds'] is not None:
        bonds = _ordered(values['bonds'], 'target bonds')
        if any(type(bond) is not TargetBond for bond in bonds):
            raise ValueError('target bonds must contain exact TargetBond records')
        values['bonds'] = tuple(TargetBond(bond.first, bond.second, bond.order)
                                for bond in bonds)
    validated = TypedTarget(**values)
    if validated != copied:
        raise ValueError('target differs from its validated value snapshot')
    return validated
