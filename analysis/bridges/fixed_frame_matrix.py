"""Bounded fixed-frame labelled-graph distance matrices, not aligned RMSD.

Inputs are trusted Python objects. The caller must independently certify chemical
identity, numbering and coordinate-to-atom correspondence, units, a shared frame,
and that every label-preserving automorphism preserves actual stereochemistry.
These assertions are not inferred or verified. No alignment, file authentication,
chemical validation, stereochemistry inference, or benchmark claim is made.
"""
from math import isfinite

from ringweave.evolution.conformer_dedup import (
    Conformer, LabelledGraph, automorphisms, _distance,
)

# Explicit ceilings bound both the returned matrix and pairwise numeric work.
_MAX_AXIS = 1024
_MAX_CELLS = 65536
_MAX_WORK = 10_000_000
_MAX_METRIC = 1e100


def _limit(value, name, ceiling):
    if type(value) is not int or not 1 <= value <= ceiling:
        raise ValueError(f'{name} must be a built-in int in [1, {ceiling}]')
    return value


def _snapshot_axis(axis, name, limit, max_nodes):
    if type(axis) not in (list, tuple) or not 1 <= len(axis) <= limit:
        raise ValueError(f'{name} must be a nonempty list or tuple within its limit')
    snapshots = []
    occurrences = set()
    for item in axis:
        if type(item) is not Conformer or type(item.graph) is not LabelledGraph:
            raise ValueError(f'{name} entries must be Conformer with LabelledGraph')
        if (not isinstance(item.graph.labels, tuple) or
                not 1 <= len(item.graph.labels) <= max_nodes or
                not isinstance(item.graph.edges, tuple) or
                len(item.graph.edges) > max_nodes * (max_nodes - 1) // 2):
            raise ValueError(f'{name} graph exceeds structural bounds')
        # Revalidate and snapshot even if a frozen instance was modified after creation.
        graph = LabelledGraph(item.graph.labels, item.graph.edges,
                              item.graph.stereo_automorphisms_certified)
        current = Conformer(item.graph_key, item.conformation_key, graph,
                            item.coordinates, old=item.old, locked=item.locked)
        if current.conformation_key in occurrences:
            raise ValueError(f'{name} has duplicate occurrence IDs')
        occurrences.add(current.conformation_key)
        snapshots.append(current)
    return tuple(snapshots)


def fixed_frame_matrix(references, observations, *, max_references, max_observations,
                       max_cells, max_nodes, max_attempts, max_pair_atom_permutations):
    """Return list-of-lists: reference rows, observation columns, input order.

    All entries must have the same graph_key and exactly equal numbered graph;
    conformation_key is the occurrence ID and must be unique within each axis.
    An ID may occur on both axes with different coordinates: it is an axis-local
    label, not evidence of the same global occurrence. If global identity matters,
    the caller must independently verify it. Coordinate correspondence, unit, common
    frame and the label graph's stereo certification remain the caller's obligations.
    No rotation or translation is fitted. Every distance minimizes over the
    complete label-preserving automorphism set computed once for the shared graph.
    The input size, cells, enumeration and cells*permutations*atoms are bounded;
    all numbers have hard ceilings. The product is a pair-work proxy count: it
    excludes complete enumeration, constant-factor scans inside _distance, and
    input reconstruction; it is not a CPU-time or memory-byte hard limit.
    A failing validation, budget or pair raises
    without returning any partial result. Each result is finite and <= 1e100,
    so it may be passed to evaluation.metrics.coverage_matching directly.
    No input is safe against arbitrary hostile Python object behavior.
    """
    _limit(max_references, 'max_references', _MAX_AXIS)
    _limit(max_observations, 'max_observations', _MAX_AXIS)
    _limit(max_cells, 'max_cells', _MAX_CELLS)
    _limit(max_nodes, 'max_nodes', 32)
    _limit(max_attempts, 'max_attempts', 1_000_000)
    _limit(max_pair_atom_permutations, 'max_pair_atom_permutations', _MAX_WORK)
    for axis, name, limit in ((references, 'references', max_references),
                              (observations, 'observations', max_observations)):
        if type(axis) not in (list, tuple) or not 1 <= len(axis) <= limit:
            raise ValueError(f'{name} must be a nonempty list or tuple within its limit')
    cells = len(references) * len(observations)
    if cells > max_cells:
        raise ValueError('matrix cell budget exceeded')
    refs = _snapshot_axis(references, 'references', max_references, max_nodes)
    obs = _snapshot_axis(observations, 'observations', max_observations, max_nodes)
    first = refs[0]
    if any(item.graph_key != first.graph_key or item.graph != first.graph
           for item in refs + obs):
        raise ValueError('all conformers must have the same graph key and numbered graph')
    permutations = automorphisms(first.graph, max_nodes=max_nodes, max_attempts=max_attempts)
    if cells * len(permutations) * len(first.graph.labels) > max_pair_atom_permutations:
        raise ValueError('pair atom permutation budget exceeded')
    matrix = []
    for ref in refs:
        row = []
        for observation in obs:
            value, _ = _distance(ref, observation, permutations)
            if not isfinite(value) or not 0 <= value <= _MAX_METRIC:
                raise ValueError('distance must be finite, nonnegative, and <= 1e100')
            row.append(value)
        matrix.append(row)
    return matrix
