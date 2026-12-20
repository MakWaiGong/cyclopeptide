"""Project a declared target's interface rows without inferring chemistry.

The input is copied and revalidated using the same value-snapshot helper as the
assembly clash bridge, before any rows are filtered. The result deliberately
retains the *full* snapshot as well as the interface-only target: consumers that
must not see non-interface rows should receive only ``interface``, not the
whole projection. Neither the snapshot nor the mask authenticates provenance,
the declared interface, or the absence of leakage. This module is not a security
boundary against malicious callbacks, mutation, or other side effects; callers
must be trusted and must prevent concurrent mutation.

All cross-boundary bonds are discarded. The remaining bonds are merely the
induced subset of the caller's declaration: this does not establish a complete
closed-assembly bond set, a chemically complete subgraph, or physical identity.
No identity or connectivity is inferred from atom or residue IDs. This is a
building block for future same-call integration, not evidence of integration,
sampling, or real-world performance.
"""

from dataclasses import dataclass

from ._snapshots import _target_snapshot
from .typed_target import TargetBond, TypedTarget


@dataclass(frozen=True, slots=True)
class InterfaceProjection:
    """Full validated snapshot, interface-only target, and original row indices.

    ``original_row_indices[i]`` identifies the full snapshot row from which row
    ``i`` of ``interface`` was selected. Rows and declared bond order retain their
    original order. Frozen records do not provide tamper resistance.
    """

    target_snapshot: TypedTarget
    interface: TypedTarget
    original_row_indices: tuple


def _select_rows(values, indices):
    """Retain whole-field unknown separately from per-row unknown entries."""
    if values is None:
        return None
    return tuple(values[index] for index in indices)


def project_target_interface(target: TypedTarget) -> InterfaceProjection:
    """Validate and project an exact ``TypedTarget`` by its declared mask.

    The shared snapshot validation runs over the *entire* supplied target first,
    including rows that will be omitted. Optional per-atom fields preserve both
    field-level ``None`` and individual entries, including ``None``, ``False``,
    and zero. Atom and residue IDs are copied only as supplied. If connectivity
    is unknown, projected bonds are ``None``; otherwise the result contains exactly
    the declared bonds whose two endpoints were selected, renumbered to interface
    row indices. A known bond set with no such bonds becomes an empty tuple.
    """
    snapshot = _target_snapshot(target)
    indices = tuple(index for index, selected in enumerate(snapshot.interface_mask)
                    if selected)
    new_index = {original: projected for projected, original in enumerate(indices)}

    bonds = None
    if snapshot.bonds is not None:
        bonds = tuple(
            TargetBond(new_index[bond.first], new_index[bond.second], bond.order)
            for bond in snapshot.bonds
            if bond.first in new_index and bond.second in new_index
        )

    interface = TypedTarget(
        coordinates=_select_rows(snapshot.coordinates, indices),
        coordinate_unit=snapshot.coordinate_unit,
        coordinate_frame=snapshot.coordinate_frame,
        elements=_select_rows(snapshot.elements, indices),
        residue_types=_select_rows(snapshot.residue_types, indices),
        interface_mask=(True,) * len(indices),
        interface_source=snapshot.interface_source,
        atom_ids=_select_rows(snapshot.atom_ids, indices),
        residue_ids=_select_rows(snapshot.residue_ids, indices),
        main_side_chain=_select_rows(snapshot.main_side_chain, indices),
        bonds=bonds,
        formal_charges=_select_rows(snapshot.formal_charges, indices),
        aromatic=_select_rows(snapshot.aromatic, indices),
        hydrogen_bond_donor=_select_rows(snapshot.hydrogen_bond_donor, indices),
        hydrogen_bond_acceptor=_select_rows(snapshot.hydrogen_bond_acceptor, indices),
    )
    return InterfaceProjection(snapshot, interface, indices)
