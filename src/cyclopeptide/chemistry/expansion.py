"""Explicit template-based expansion of unit graphs into atom graphs.

This is a structural expansion primitive, not a chemical validity checker.
Templates must already encode any leaving-group treatment required by a
reaction. Valence, connectivity, peptide-level cyclization and stereochemistry
must be checked separately by a domain-aware validator.
"""
from dataclasses import dataclass
from numbers import Real
from typing import Mapping, Tuple

from .subgraph import UnitGraph


def _label(value, name):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f'{name} must be a nonempty string')
    return value


def _order(value):
    if isinstance(value, bool) or not isinstance(value, Real) or value not in (1, 2, 3, 1.5):
        raise ValueError('bond order must be 1, 1.5, 2 or 3')
    return float(value)


@dataclass(frozen=True)
class AtomTemplate:
    name: str
    element: str
    formal_charge: int = 0
    stereochemistry: str = ''

    def __post_init__(self):
        _label(self.name, 'atom name')
        _label(self.element, 'element')
        if isinstance(self.formal_charge, bool) or not isinstance(self.formal_charge, int):
            raise ValueError('formal charge must be an integer')
        if not isinstance(self.stereochemistry, str):
            raise ValueError('stereochemistry must be a string')


@dataclass(frozen=True)
class TemplateBond:
    first: str
    second: str
    order: float

    def __post_init__(self):
        _label(self.first, 'first atom')
        _label(self.second, 'second atom')
        if self.first == self.second:
            raise ValueError('bond cannot connect an atom to itself')
        object.__setattr__(self, 'order', _order(self.order))


@dataclass(frozen=True)
class UnitTemplate:
    name: str
    atoms: Tuple[AtomTemplate, ...]
    bonds: Tuple[TemplateBond, ...]
    # Each pair names one port and its actual bonding atom.
    ports: Tuple[Tuple[str, str], ...]
    # Template identity includes the unit-level stereochemistry. Atom-level
    # labels are provided explicitly and are not inferred from this value.
    unit_stereochemistry: str = ''

    def __post_init__(self):
        _label(self.name, 'template name')
        if not isinstance(self.unit_stereochemistry, str):
            raise ValueError('unit stereochemistry must be a string')
        if not isinstance(self.atoms, tuple) or not self.atoms or any(not isinstance(a, AtomTemplate) for a in self.atoms):
            raise ValueError('atoms must be a nonempty tuple of AtomTemplate')
        if not isinstance(self.bonds, tuple) or any(not isinstance(b, TemplateBond) for b in self.bonds):
            raise ValueError('bonds must be a tuple of TemplateBond')
        if not isinstance(self.ports, tuple):
            raise ValueError('ports must be a tuple of name and atom pairs')
        names = {a.name for a in self.atoms}
        if len(names) != len(self.atoms):
            raise ValueError('atom names must be unique')
        seen_bonds = set()
        for bond in self.bonds:
            key = frozenset((bond.first, bond.second))
            if not key <= names or key in seen_bonds:
                raise ValueError('template bonds must be unique and reference known atoms')
            seen_bonds.add(key)
        port_names = set()
        for pair in self.ports:
            if not isinstance(pair, tuple) or len(pair) != 2:
                raise ValueError('port must be a (name, atom) tuple')
            name, atom = pair
            _label(name, 'port name')
            _label(atom, 'port atom')
            if name in port_names or atom not in names:
                raise ValueError('port names must be unique and reference known atoms')
            port_names.add(name)


@dataclass(frozen=True)
class Atom:
    index: int
    unit: str
    name: str
    element: str
    formal_charge: int
    stereochemistry: str
    unit_stereochemistry: str
    unit_template: str


@dataclass(frozen=True)
class Bond:
    first: int
    second: int
    order: float
    source: str
    origin_kind: str


@dataclass(frozen=True)
class AtomGraph:
    atoms: Tuple[Atom, ...]
    bonds: Tuple[Bond, ...]

    @property
    def atom_to_unit(self):
        return tuple(a.unit for a in self.atoms)


def expand_units(graph: UnitGraph, templates: Mapping[str, UnitTemplate],
                 connection_orders: Mapping[str, float]) -> AtomGraph:
    """Expand explicitly registered templates and connection bond orders.

    Templates are keyed by (template name, unit stereochemistry), so different
    stereochemical variants of the same template may coexist. Atom order follows
    graph unit order then template atom order. Every graph
    port and unit stereochemistry must match the selected template; missing
    rule/template is an error. Atom-level stereochemistry is not inferred.
    Chemistry-specific compatibility and final validity remain the caller's
    responsibility: this function does not infer them from a bond order.
    """
    if not isinstance(graph, UnitGraph):
        raise ValueError('graph must be a UnitGraph')
    if not isinstance(templates, Mapping) or not isinstance(connection_orders, Mapping):
        raise ValueError('templates and connection_orders must be mappings')
    atoms, bonds, indices, port_maps = [], [], {}, {}
    for unit in graph.units:
        template = templates.get((unit.template, unit.stereochemistry))
        if not isinstance(template, UnitTemplate) or template.name != unit.template:
            raise ValueError(f'missing or mismatched template {unit.template!r}')
        if template.unit_stereochemistry != unit.stereochemistry:
            raise ValueError(f'unit stereochemistry does not match template {unit.id!r}')
        ports = dict(template.ports)
        if set(unit.ports) != set(ports):
            raise ValueError(f'unit ports do not match template {unit.id!r}')
        port_maps[unit.id] = ports
        for atom in template.atoms:
            index = len(atoms)
            indices[(unit.id, atom.name)] = index
            atoms.append(Atom(index, unit.id, atom.name, atom.element,
                              atom.formal_charge, atom.stereochemistry, unit.stereochemistry,
                              unit.template))
        for bond in template.bonds:
            bonds.append(Bond(indices[(unit.id, bond.first)], indices[(unit.id, bond.second)],
                              bond.order, 'template', 'template'))
    seen = {frozenset((b.first, b.second)) for b in bonds}
    for edge in graph.edges:
        if edge.rule not in connection_orders:
            raise ValueError(f'missing connection order {edge.rule!r}')
        a = indices[(edge.first.unit, port_maps[edge.first.unit][edge.first.port])]
        b = indices[(edge.second.unit, port_maps[edge.second.unit][edge.second.port])]
        key = frozenset((a, b))
        if len(key) != 2 or key in seen:
            raise ValueError('connection would duplicate a bond or create a self-bond')
        seen.add(key)
        bonds.append(Bond(a, b, _order(connection_orders[edge.rule]), edge.rule, 'connection'))
    return AtomGraph(tuple(atoms), tuple(bonds))
