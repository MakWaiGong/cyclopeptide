"""Conservative unit-topology and RDKit atom-graph admission pipeline.

This explicitly composes existing checks. Passing does not prove peptide
identity, stereochemistry, template chemistry, reasonable geometry or binding.
"""
from dataclasses import dataclass

from .expansion import expand_units
from .rdkit_validation import validate_atom_graph
from .subgraph import UnitGraph
from .topology import analyze_topology


@dataclass(frozen=True)
class AdmissionResult:
    admitted: bool
    topology: object
    atoms: object
    chemistry: object
    reason: str


def admit_unit_graph(graph, templates, connection_orders, *, compatibility):
    """Check caller-supplied edge rules, conservative topology and RDKit valence.

    A compatible literal True is required for every unit edge. Unsupported
    templates and malformed inputs raise; a topological or RDKit validation
    rejection returns admitted=False with evidence. RDKit's implicit-hydrogen
    assumptions and unverified stereochemistry warnings remain in chemistry.
    """
    if not isinstance(graph, UnitGraph) or not callable(compatibility):
        raise ValueError('unit graph and edge compatibility callback required')
    units = {unit.id: unit for unit in graph.units}
    for edge in graph.edges:
        accepted = compatibility(units[edge.first.unit], edge.first.port,
                                 units[edge.second.unit], edge.second.port, edge.rule)
        if accepted is not True:
            return AdmissionResult(False, None, None, None, 'edge_incompatible')
    topology = analyze_topology(graph)
    if not topology.admitted:
        return AdmissionResult(False, topology, None, None, 'topology_rejected')
    atoms = expand_units(graph, templates, connection_orders)
    chemistry = validate_atom_graph(atoms)
    return AdmissionResult(chemistry.valid, topology, atoms, chemistry,
                           'admitted' if chemistry.valid else 'chemistry_rejected')
