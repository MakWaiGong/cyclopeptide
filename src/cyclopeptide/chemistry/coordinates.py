"""Explicit binding of caller-labelled coordinates to an expanded atom graph.

This checks the consistency of supplied atom labels and indices, not whether a
source file or caller labelled each coordinate correctly. Provenance, units,
coordinate frame and chemical identity still require independent validation.
"""
from dataclasses import dataclass

from .expansion import Atom, AtomGraph
from ..flow.core import _coordinates


@dataclass(frozen=True)
class AtomCoordinate:
    atom: Atom
    coordinate: tuple[float, float, float]


@dataclass(frozen=True)
class BoundCoordinates:
    graph: AtomGraph
    coordinates: tuple[tuple[float, float, float], ...]


def bind_atom_coordinates(graph, records):
    """Align atom-labelled records to graph order, rejecting all mismatches.

    Records may arrive in any order; each carries an Atom from the target graph
    including index, unit, template, atom and stereochemical metadata. A complete
    one-to-one set is required. The result is not proof that coordinates are
    correctly assigned in the source: it verifies the labels the caller supplies.
    """
    if not isinstance(graph, AtomGraph):
        raise ValueError('graph must be an AtomGraph')
    if not graph.atoms or any(type(a) is not Atom or type(a.index) is not int or a.index != i
                              for i, a in enumerate(graph.atoms)):
        raise ValueError('graph must have nonempty, consecutively indexed atoms')
    try:
        records = tuple(records)
    except TypeError:
        raise ValueError('records must be an iterable') from None
    if len(records) != len(graph.atoms):
        raise ValueError('exactly one record per graph atom is required')
    points = [None] * len(graph.atoms)
    for record in records:
        if not isinstance(record, AtomCoordinate) or type(record.atom) is not Atom:
            raise ValueError('records must contain AtomCoordinate with Atom labels')
        index = record.atom.index
        if type(index) is not int or not 0 <= index < len(points):
            raise ValueError('record atom index out of range')
        if points[index] is not None:
            raise ValueError('duplicate atom coordinate record')
        if record.atom != graph.atoms[index]:
            raise ValueError('record atom identity does not match graph')
        points[index] = _coordinates((record.coordinate,), 'atom coordinate')[0]
    return BoundCoordinates(graph, tuple(points))
