"""Caller-declared orientation inputs, with structural validation only.

The graph indices refer to the caller's atom ordering (the existing AtomGraph
stores atoms as a tuple and generated Atom.index values follow that ordering).
This module neither binds nor compares an actual graph, checks adjacency, nor
verifies chemistry or stereochemical assignments. A caller's ``verified``
status is an assertion, not certification by this module.

The geometric primitive in chiral_features consumes a center and exactly three
ordered neighbors. This representation likewise requires exactly three selected
neighbors; it does not assert that these are all of the center's graph neighbors.
For a four-neighbor center the caller must explicitly select and order three and
document the convention, including how the omitted neighbor is accounted for;
no neighbor is selected implicitly. The direction value is not a CIP R/S label,
and no conversion from R/S is provided or implied. An experimental inference
adapter passes these declarations to the orientation-conditioned network;
independent endpoint stereochemical verification remains necessary.
"""

from dataclasses import dataclass
from typing import Optional, Tuple


def _optional_text(value, name):
    if value is not None and (type(value) is not str or not value.strip()):
        raise ValueError(f"{name} must be None or a nonblank string")


def _index(value, name):
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")


@dataclass(frozen=True)
class StereoCenterDeclaration:
    """A caller's explicit, ordered center and orientation declaration.

    ``direction`` is -1, 0, 1, or None (unknown). Zero is an explicit no-label
    value as in the existing primitive, not a verified orientation. The caller
    supplies ``direction_semantics`` describing the sign convention relative to
    this precise neighbor order, and ``label_source`` identifying its source;
    None visibly records unknown information. ``verification_evidence`` is the
    caller's provenance statement, not an independently checked certificate.
    All fields are required explicitly, including unknown values and review
    status; no label is derived from R/S or other atom metadata.
    """

    center: int
    neighbors: Tuple[int, int, int]
    direction: Optional[int]
    direction_semantics: Optional[str]
    label_source: Optional[str]
    review_status: str
    verification_evidence: Optional[str]

    def __post_init__(self):
        _index(self.center, "center")
        if type(self.neighbors) is not tuple or len(self.neighbors) != 3:
            raise ValueError("neighbors must be a tuple of exactly three ordered indices")
        for neighbor in self.neighbors:
            _index(neighbor, "neighbor")
        if len(set((self.center,) + self.neighbors)) != 4:
            raise ValueError("center and neighbors must be distinct")
        if self.direction is not None and (type(self.direction) is not int or self.direction not in (-1, 0, 1)):
            raise ValueError("direction must be -1, 0, 1, or None")
        _optional_text(self.direction_semantics, "direction_semantics")
        _optional_text(self.label_source, "label_source")
        _optional_text(self.verification_evidence, "verification_evidence")
        if type(self.review_status) is not str or self.review_status not in ("unreviewed", "verified"):
            raise ValueError("review_status must be 'unreviewed' or 'verified'")
        if self.review_status == "verified" and (
            self.direction not in (-1, 1)
            or self.direction_semantics is None
            or self.label_source is None
            or self.verification_evidence is None
        ):
            raise ValueError("verified declarations require a nonzero direction, semantics, source and evidence")


@dataclass(frozen=True)
class StereoCondition:
    """Declarations for one explicitly described graph-index namespace.

    ``graph_identity`` and ``indexing_description`` are opaque caller-provided
    statements, not validated bindings. None makes a missing identity or mapping
    visible; either missing field prevents any declaration being marked verified.
    A tuple (possibly empty, explicitly supplied) preserves center order. Indices
    are checked against ``atom_count``, not against actual atoms or bonds.
    """

    atom_count: int
    graph_identity: Optional[str]
    indexing_description: Optional[str]
    centers: Tuple[StereoCenterDeclaration, ...]

    def __post_init__(self):
        if type(self.atom_count) is not int or self.atom_count <= 0:
            raise ValueError("atom_count must be a positive integer")
        _optional_text(self.graph_identity, "graph_identity")
        _optional_text(self.indexing_description, "indexing_description")
        if type(self.centers) is not tuple or any(type(row) is not StereoCenterDeclaration for row in self.centers):
            raise ValueError("centers must be a tuple of StereoCenterDeclaration objects")
        if len({row.center for row in self.centers}) != len(self.centers):
            raise ValueError("center indices must be unique")
        for row in self.centers:
            if any(index >= self.atom_count for index in (row.center,) + row.neighbors):
                raise ValueError("center or neighbor index is out of range")
            if row.review_status == "verified" and (
                self.graph_identity is None or self.indexing_description is None
            ):
                raise ValueError("verified declarations require graph identity and indexing description")
