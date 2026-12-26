"""Trainable graph-conditioned linear velocity field; not a neural network.

``FlowCondition.graph`` must be an explicit ``AtomGraph`` whose atom indices
match coordinate rows.  Each undirected bond contributes its order times the
relative vector (and a smooth radial-normalized version); the contributions
are averaged by neighbour count. Isolated atoms have zero graph features.
Four analogous target-contact features are exactly those of the existing
``LinearConditionalVelocity``. Each feature also has a time-scaled version.

The eight shared scalars do not encode atom type, charge, chirality, unit or
template identity, bond provenance, or chemistry. Bond orders are numerical
weights, not a validity check. Supplying templates or differently labelled atoms
does not change the field unless connectivity, order, or coordinates change.
This prototype makes no molecular validity or model performance claims.
"""

from math import fsum, hypot
from random import Random

from ..chemistry.expansion import Atom, AtomGraph, Bond
from .core import FlowCondition, _coordinates, _number, _time, flow_matching_loss, linear_path, target_velocity
from .trainable import LinearConditionalVelocity, TrainingSample, _basis as _target_basis, _finite


def _graph_basis(coordinates, time, condition):
    x = _coordinates(coordinates, "coordinates")
    t = _time(time)
    if not isinstance(condition, FlowCondition) or not isinstance(condition.graph, AtomGraph):
        raise ValueError("condition.graph must be an AtomGraph")
    graph = condition.graph
    if not isinstance(graph.atoms, tuple) or len(graph.atoms) != len(x):
        raise ValueError("graph atoms must match coordinate count")
    if any(not isinstance(a, Atom) or isinstance(a.index, bool) or
           not isinstance(a.index, int) or a.index != i
           for i, a in enumerate(graph.atoms)):
        raise ValueError("atom indices must match coordinate row positions")
    if not isinstance(graph.bonds, tuple):
        raise ValueError("graph bonds must be a tuple")
    neighbours = [[] for _ in x]
    seen = set()
    for bond in graph.bonds:
        if not isinstance(bond, Bond):
            raise ValueError("graph bonds must contain Bond instances")
        a, b = bond.first, bond.second
        if any(isinstance(i, bool) or not isinstance(i, int) or not 0 <= i < len(x)
               for i in (a, b)) or a == b:
            raise ValueError("bond indices must be distinct and in range")
        key = (min(a, b), max(a, b))
        if key in seen:
            raise ValueError("duplicate bond")
        seen.add(key)
        order = _number(bond.order, "bond order")
        if order not in (1.0, 1.5, 2.0, 3.0):
            raise ValueError("bond order must be 1, 1.5, 2 or 3")
        neighbours[a].append((b, order))
        neighbours[b].append((a, order))

    target = _target_basis(x, t, condition)
    rows = []
    try:
        for i, adjacent in enumerate(neighbours):
            differences = [(tuple(_finite(x[j][k] - x[i][k]) for k in range(3)), order)
                           for j, order in adjacent]
            radial = []
            for d, order in differences:
                scale = max(1.0, *(abs(v) for v in d))
                norm = hypot(1.0 / scale, *(v / scale for v in d))
                radial.append((tuple(_finite((v / scale) / norm) for v in d), order))
            n = len(adjacent)
            mean_d = tuple(_finite(fsum((v[k] / n) * order for v, order in differences))
                           for k in range(3)) if n else (0.0, 0.0, 0.0)
            mean_r = tuple(_finite(fsum((v[k] / n) * order for v, order in radial))
                           for k in range(3)) if n else (0.0, 0.0, 0.0)
            rows.append(target[i] + (mean_d, tuple(t * v for v in mean_d),
                                     mean_r, tuple(t * v for v in mean_r)))
    except (OverflowError, ValueError):
        raise ValueError("non-finite numerical result") from None
    return tuple(rows)


class GraphConditionalVelocity(LinearConditionalVelocity):
    """Eight shared finite scalars; callable by ``integrate``.

    Parameter order is target displacement, time*displacement, target radial,
    time*radial, followed by the same four features for graph neighbours.
    ``seed`` uses a private deterministic RNG; default parameters are zero.
    The inherited ``step`` performs deterministic full-batch gradient descent.
    """

    def __init__(self, parameters=None, *, seed=None):
        if parameters is not None and seed is not None:
            raise ValueError("supply parameters or seed, not both")
        if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int)):
            raise ValueError("seed must be an integer")
        if parameters is None:
            rng = Random(seed) if seed is not None else None
            parameters = [rng.uniform(-0.05, 0.05) for _ in range(8)] if rng else [0.0] * 8
        self.parameters = parameters

    @property
    def parameters(self):
        return self._parameters

    @parameters.setter
    def parameters(self, values):
        try:
            values = tuple(values)
        except TypeError:
            raise ValueError("parameters must have eight finite values") from None
        if len(values) != 8:
            raise ValueError("parameters must have eight finite values")
        self._parameters = tuple(_number(v, "parameter") for v in values)

    def _predict(self, basis):
        try:
            return tuple(tuple(_finite(fsum(w * row[j][k] for j, w in enumerate(self.parameters)))
                               for k in range(3)) for row in basis)
        except (OverflowError, ValueError):
            raise ValueError("non-finite numerical result") from None

    def __call__(self, coordinates, time, condition):
        return self._predict(_graph_basis(coordinates, time, condition))

    def loss_and_gradient(self, samples):
        """Equal-sample mean 3N-normalized loss and exact parameter gradient."""
        try:
            samples = tuple(samples)
        except TypeError:
            raise ValueError("samples must be a nonempty iterable") from None
        if not samples:
            raise ValueError("samples must be a nonempty iterable")
        losses, gradients = [], []
        try:
            for sample in samples:
                if not isinstance(sample, TrainingSample):
                    raise ValueError("samples must contain TrainingSample instances")
                position = linear_path(sample.start, sample.endpoint, sample.time)
                reference = target_velocity(sample.start, sample.endpoint)
                features = _graph_basis(position, sample.time, sample.condition)
                prediction = self._predict(features)
                losses.append(flow_matching_loss(prediction, sample.start, sample.endpoint))
                denominator = 3 * len(position)
                gradients.append(tuple(_finite(fsum(
                    (2.0 * ((pred[k] - ref[k]) / denominator)) * row[j][k]
                    for row, pred, ref in zip(features, prediction, reference)
                    for k in range(3))) for j in range(8)))
            count = len(samples)
            return (_finite(fsum(v / count for v in losses)),
                    tuple(_finite(fsum(g[j] / count for g in gradients)) for j in range(8)))
        except OverflowError:
            raise ValueError("non-finite numerical result") from None
