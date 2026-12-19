"""Reproducible, caller-supplied fixed-graph training pairs, not a data loader.

Only structural AtomGraph fields, target protein coordinates, and indices into
those target coordinates are accepted as conditioning inputs. The caller is
responsible for their provenance, atom correspondence, and for ensuring they
do not encode peptide labels. No templates, datasets, contacts or shapes are
inferred. In repair mode K denotes retained atom indices, not frozen atoms;
shape and contact hints are deliberately absent. This is a synthetic corruption
protocol, not a chemistry validator or a model of true cross-graph edits.
Validation/test repair starts are deliberately constructed from perturbed
endpoints: they are reconstruction diagnostics, not unconditional generation
inputs or valid benchmark predictions without a protocol that allows them.
PairRecord also exposes reproducibility seeds and scales; in repair mode these
can reveal the clean endpoint from the generated start. Never expose repair
records or their construction metadata as blind benchmark inputs.

Assign every parent complex to exactly one split *before* generating pairs.
A keyed local RNG makes a pair reproducible independently of input order and
other samples. Pair metadata records the seed and replica; duplicate source IDs
are rejected. Output coordinate tuples are immutable and each FlowCondition
access returns an independent copy of the sample, condition, graph and data;
the returned conditions use ordinary mutable dictionaries for compatibility
with the existing flow API.
"""

from copy import deepcopy
from dataclasses import dataclass
from collections import Counter
from hashlib import sha256
import json
from random import Random
from collections.abc import Mapping

from .core import FlowCondition, _coordinates, _number
from .trainable import TrainingSample
from ..chemistry.expansion import Atom, AtomGraph, Bond
from ..chemistry.coordinates import BoundCoordinates


@dataclass(frozen=True)
class LabeledStructure:
    """Caller-owned example; endpoint and graph share the same atom ordering.

    interface_indices refer to target protein rows, retained_indices to peptide
    rows. The retained set and its complement must both be nonempty. A source
    ID identifies one structure; several sources may have the same parent ID.
    """
    source_id: str
    parent_id: str
    graph: AtomGraph
    target_coordinates: object
    interface_indices: object
    endpoint: object
    retained_indices: object


@dataclass(frozen=True)
class PairRecord:
    parent_id: str
    source_id: str
    split: str
    mode: str
    seed: int
    replica: int
    global_sigma: float
    retained_sigma: float
    fragment_sigma: float
    _sample: TrainingSample

    @property
    def sample(self):
        """Return an isolated sample; changes cannot affect this record."""
        return deepcopy(self._sample)


def _identifier(value, name):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a nonempty string")
    return value


def _indices(value, size, name):
    if isinstance(value, (str, bytes, Mapping)):
        raise ValueError(f"{name} must be a nonempty sequence of unique indices")
    try:
        indices = tuple(value)
    except TypeError:
        raise ValueError(f"{name} must be a nonempty sequence of unique indices") from None
    if (not indices or any(isinstance(i, bool) or not isinstance(i, int) or
                           i < 0 or i >= size for i in indices) or
            len(set(indices)) != len(indices)):
        raise ValueError(f"{name} must be a nonempty sequence of unique indices in range")
    return tuple(sorted(indices))


def _graph(value, count):
    # Restrict the graph to known structural records instead of accepting opaque
    # caller data that could smuggle the complete clean coordinates into C.
    if (type(value) is not AtomGraph or not isinstance(value.atoms, tuple) or
            not isinstance(value.bonds, tuple) or len(value.atoms) != count):
        raise ValueError("graph must be an AtomGraph matching endpoint atom count")
    for i, atom in enumerate(value.atoms):
        if (type(atom) is not Atom or type(atom.index) is not int or atom.index != i or
                any(type(s) is not str for s in (atom.unit, atom.name, atom.element,
                                                  atom.stereochemistry, atom.unit_stereochemistry,
                                                  atom.unit_template)) or
                type(atom.formal_charge) is not int):
            raise ValueError("graph atoms must be indexed structural Atom records")
    seen_bonds = set()
    for bond in value.bonds:
        if (type(bond) is not Bond or type(bond.first) is not int or
                type(bond.second) is not int or not 0 <= bond.first < count or
                not 0 <= bond.second < count or bond.first == bond.second or
                type(bond.source) is not str or type(bond.origin_kind) is not str or
                _number(bond.order, "bond order") not in (1.0, 1.5, 2.0, 3.0)):
            raise ValueError("graph bonds must be structural Bond records")
        pair = tuple(sorted((bond.first, bond.second)))
        if pair in seen_bonds:
            raise ValueError("graph bonds must not contain duplicate atom pairs")
        seen_bonds.add(pair)
    return deepcopy(value)


def _snapshot(example):
    if not isinstance(example, LabeledStructure):
        raise ValueError("examples must contain LabeledStructure instances")
    source = _identifier(example.source_id, "source_id")
    parent = _identifier(example.parent_id, "parent_id")
    endpoint_input = example.endpoint
    if isinstance(endpoint_input, BoundCoordinates):
        if endpoint_input.graph != example.graph:
            raise ValueError("bound endpoint graph does not match example graph")
        endpoint_input = endpoint_input.coordinates
    endpoint = _coordinates(endpoint_input, "endpoint")
    target = _coordinates(example.target_coordinates, "target_coordinates")
    if target == endpoint:
        raise ValueError("target coordinates must not equal the complete peptide endpoint")
    graph = _graph(example.graph, len(endpoint))
    interface = _indices(example.interface_indices, len(target), "interface_indices")
    # Catch an exact copy of every endpoint row hidden among interface atoms,
    # including reordered rows and duplicate coordinates. This is only a narrow
    # sanity check: it cannot detect transformed, encoded or partial leakage.
    if not (Counter(endpoint) - Counter(target[i] for i in interface)):
        raise ValueError("interface contains every clean endpoint coordinate")
    retained = _indices(example.retained_indices, len(endpoint), "retained_indices")
    if len(retained) == len(endpoint):
        raise ValueError("retained_indices must leave a nonempty selected fragment")
    return source, parent, graph, target, interface, endpoint, retained


def _splits(assignments, parents):
    if not isinstance(assignments, Mapping) or set(assignments) != {"train", "val", "test"}:
        raise ValueError("assignments must contain exactly train, val and test")
    lookup = {}
    for split in ("train", "val", "test"):
        values = assignments[split]
        if isinstance(values, (str, bytes, Mapping)):
            raise ValueError("each split must be a collection of parent IDs")
        try:
            values = tuple(values)
        except TypeError:
            raise ValueError("each split must be a collection of parent IDs") from None
        for parent in values:
            _identifier(parent, "parent_id")
            if parent in lookup:
                raise ValueError("parent IDs must be unique and splits disjoint")
            lookup[parent] = split
    if set(lookup) != parents:
        raise ValueError("assignments must cover exactly the supplied parent IDs")
    return lookup


def _rng(seed, parent, source, split, mode, replica):
    key = json.dumps([seed, parent, source, split, mode, replica], ensure_ascii=True,
                     separators=(",", ":")).encode("utf-8")
    return Random(int.from_bytes(sha256(key).digest(), "big"))


def build_training_pairs(examples, assignments, *, seed, replicas=1,
                         global_sigma=1.0, retained_sigma=0.1, fragment_sigma=1.0):
    """Return tuple of PairRecord ordered by split, source, replica, mode.

    Exactly one global and one repair pair per replica are made. Global starts
    are iid normal around the centroid of interface target coordinates. Repair
    starts perturb every retained atom independently; every selected atom gets
    a shared random displacement plus independent noise. All three scales must
    be positive. Any unrepresentable or numerically unchanged corruption is
    rejected instead of silently producing a zero target velocity. Each pair
    samples its own uniform flow time with a private RNG.
    """
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer")
    if isinstance(replicas, bool) or not isinstance(replicas, int) or replicas <= 0:
        raise ValueError("replicas must be a positive integer")
    scales = tuple(_number(x, name) for x, name in
                   ((global_sigma, "global_sigma"), (retained_sigma, "retained_sigma"),
                    (fragment_sigma, "fragment_sigma")))
    if any(x <= 0 for x in scales):
        raise ValueError("noise scales must be positive")
    if isinstance(examples, (str, bytes, Mapping)):
        raise ValueError("examples must be a nonempty iterable")
    try:
        snapshots = tuple(_snapshot(example) for example in examples)
    except TypeError:
        raise ValueError("examples must be a nonempty iterable") from None
    if not snapshots:
        raise ValueError("examples must be a nonempty iterable")
    sources = [item[0] for item in snapshots]
    if len(set(sources)) != len(sources):
        raise ValueError("source IDs must be unique")
    lookup = _splits(assignments, {item[1] for item in snapshots})
    order = {"train": 0, "val": 1, "test": 2}
    snapshots = sorted(snapshots, key=lambda x: (order[lookup[x[1]]], x[0]))
    records = []
    for source, parent, graph, target, interface, endpoint, retained in snapshots:
        split = lookup[parent]
        # Averaging scaled values avoids overflow in a straightforward sum.
        from math import fsum
        try:
            centre = tuple(fsum(target[i][axis] / len(interface) for i in interface)
                           for axis in range(3))
            centre = _coordinates((centre,), "interface centroid")[0]
        except OverflowError:
            raise ValueError("non-finite interface centroid") from None
        for replica in range(replicas):
            for mode in ("glob", "repair"):
                rng = _rng(seed, parent, source, split, mode, replica)
                if mode == "glob":
                    start = tuple(tuple(c + scales[0] * rng.gauss(0, 1) for c in centre)
                                  for _ in endpoint)
                else:
                    displacement = tuple(scales[2] * rng.gauss(0, 1) for _ in range(3))
                    keep = set(retained)
                    start = tuple(tuple(x + (0 if i in keep else displacement[j]) +
                                        (scales[1] if i in keep else scales[2]) * rng.gauss(0, 1)
                                        for j, x in enumerate(row))
                                  for i, row in enumerate(endpoint))
                start = _coordinates(start, "corrupted start")
                if any(a == b for a, b in zip(start, endpoint)):
                    raise ValueError("corruption must change every peptide atom")
                data = {"target_coordinates": target, "interface_indices": interface, "mode": mode}
                if mode == "repair":
                    data.update({"retained_indices": retained,
                                 "retained_coordinates": tuple(start[i] for i in retained),
                                 "shape_hint": None, "contact_hint": None})
                condition = FlowCondition(deepcopy(graph), deepcopy(data))
                sample = TrainingSample(start, endpoint, rng.random(), condition)
                records.append(PairRecord(parent, source, split, mode, seed, replica,
                                          *scales, sample))
    return tuple(records)
