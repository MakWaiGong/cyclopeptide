"""Explicit target-coordinate and interface selection primitives.

This module does not load a structure file, interpret molecular identity, infer
coordinate units, or find an interface. Every coordinate, residue label and
region member is supplied by the caller. In particular, a region is represented
only by the target rows that the caller has already assigned to it: no geometric
shape, boundary convention, distance or atom filter is implied.

The output condition fields use the repair velocity / TorchVelocityAdapter
convention, not a universal FlowCondition interface-selection convention.
FlowCondition itself does not interpret indices, and other velocity fields may
use all target coordinates instead of the selected rows.

Residue labels are nonblank opaque strings in a caller-defined identity
namespace. Whitespace is not stripped or otherwise normalized: labels are
matched exactly as supplied. The caller must use distinct labels for distinct
residues (including chain, model or insertion distinctions where relevant) and
must label every target row when selecting by residue. This module cannot verify
those labels against a source.
"""

from collections.abc import Mapping, Set
from dataclasses import dataclass

from .core import _coordinates


def _ordered(value, name):
    if isinstance(value, (str, bytes, Mapping, Set)):
        raise ValueError(f"{name} must be an ordered iterable")
    try:
        return tuple(value)
    except TypeError:
        raise ValueError(f"{name} must be an ordered iterable") from None


def _labels(value, name):
    labels = _ordered(value, name)
    if not labels or any(type(label) is not str or not label.strip() for label in labels):
        raise ValueError(f"{name} must contain nonblank strings")
    return labels


@dataclass(frozen=True)
class TargetStructure:
    """Caller-supplied coordinate rows and optional parallel residue labels.

    Rows retain their original order and include every supplied point. Labels are
    required only for residue-based selection; a label may occur on many rows.
    No association with an atom, chain, unit or source file is inferred.
    """

    coordinates: object
    residue_ids: object = None

    def __post_init__(self):
        rows = _ordered(self.coordinates, "target coordinates")
        rows = tuple(_ordered(row, "target coordinate") for row in rows)
        object.__setattr__(self, "coordinates", _coordinates(rows, "target coordinates"))
        if self.residue_ids is not None:
            labels = _labels(self.residue_ids, "residue_ids")
            if len(labels) != len(rows):
                raise ValueError("residue_ids must correspond to every target row")
            object.__setattr__(self, "residue_ids", labels)


@dataclass(frozen=True)
class ResidueInterface:
    """Exact opaque residue IDs, without an inferred chain or atom filter."""

    residue_ids: object

    def __post_init__(self):
        labels = _labels(self.residue_ids, "interface residue_ids")
        if len(set(labels)) != len(labels):
            raise ValueError("interface residue_ids must be unique")
        object.__setattr__(self, "residue_ids", labels)


@dataclass(frozen=True)
class RegionInterface:
    """Explicit target-row membership of a caller-defined spatial region.

    These indices do not define or validate the geometry or boundary of the
    region. They are zero-based, refer to TargetStructure.coordinates, and are
    preserved in the caller's order. The caller must compute membership outside
    this module using its own explicit region specification.
    """

    row_indices: object

    def __post_init__(self):
        indices = _ordered(self.row_indices, "region row_indices")
        if (not indices or any(type(index) is not int or index < 0 for index in indices)
                or len(set(indices)) != len(indices)):
            raise ValueError("region row_indices must contain unique nonnegative integers")
        object.__setattr__(self, "row_indices", indices)


def target_condition_data(target, interface):
    """Return repair-velocity-style condition fields for a selected interface.

    The result contains the full ``target_coordinates`` and the selected
    ``interface_indices``; the caller supplies the existing mode and, for
    repair, its other required fields. RepairConditionalVelocity and
    TorchVelocityAdapter interpret the indices to select interface rows.
    FlowCondition does not select rows itself. LinearConditionalVelocity and
    GraphConditionalVelocity ignore these indices and use the full target; do
    not assume this mapping restricts their input to the selected interface.
    Residue selection includes every row with a selected label in structure order.
    Region selection preserves the caller's row order. Unknown labels and invalid
    indices are rejected rather than silently omitted. The returned data are not
    evidence of correct source identity, region membership, or binding.
    """
    if type(target) is not TargetStructure:
        raise ValueError("target must be a TargetStructure")
    if type(interface) is ResidueInterface:
        if target.residue_ids is None:
            raise ValueError("residue selection requires a label for every target row")
        selected = set(interface.residue_ids)
        if selected - set(target.residue_ids):
            raise ValueError("interface contains unknown residue IDs")
        indices = tuple(i for i, label in enumerate(target.residue_ids) if label in selected)
    elif type(interface) is RegionInterface:
        indices = interface.row_indices
        if any(index >= len(target.coordinates) for index in indices):
            raise ValueError("region row index out of range")
    else:
        raise ValueError("interface must be a ResidueInterface or RegionInterface")
    return {"target_coordinates": target.coordinates, "interface_indices": indices}
