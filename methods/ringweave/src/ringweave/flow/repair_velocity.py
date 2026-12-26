"""A small, conditional, trainable fixed-graph velocity prototype.

The 14 shared scalar weights multiply equivariant vectors, not a neural network.
The first eight features are the graph model's target and bond features, except
that only interface target rows are selected. Four further features multiply
interface displacement and its time-scaled version by the repair-mode flag and
by the per-atom retained mask, respectively. The last two are the corresponding
retained *initial* coordinate minus the current coordinate, and its time-scaled
version; they are zero for other atoms. Retained atoms are not frozen.

No clean endpoint is read as a condition. The caller must ensure the provenance
of targets and retained initial coordinates: no value check can prove the absence
of label leakage. This finite-parameter prototype does not represent actual
fragment shape, chirality or chemical features and makes no formal model
performance or molecular validity claim.
"""

from collections.abc import Mapping
from math import fsum
from random import Random

from .core import (FlowCondition, _coordinates, _number, _time,
                   flow_matching_loss, linear_path, target_velocity)
from .graph_velocity import GraphConditionalVelocity, _graph_basis
from .trainable import TrainingSample, _finite
from .training_data import _graph


_COUNT = 14


def _indices(value, size, name):
    if isinstance(value, (str, bytes, Mapping)):
        raise ValueError(f"{name} must contain unique indices")
    try:
        result = tuple(value)
    except TypeError:
        raise ValueError(f"{name} must contain unique indices") from None
    if (not result or any(type(i) is not int or not 0 <= i < size for i in result)
            or len(set(result)) != len(result)):
        raise ValueError(f"{name} must contain unique indices in range")
    return result


def _condition(coordinates, condition):
    if not isinstance(condition, FlowCondition) or not isinstance(condition.data, Mapping):
        raise ValueError("condition must contain a mapping")
    data = condition.data
    common = {"target_coordinates", "interface_indices", "mode"}
    if not common <= set(data):
        raise ValueError("missing required conditioning fields")
    mode = data["mode"]
    if mode not in ("glob", "repair") or type(mode) is not str:
        raise ValueError("mode must be glob or repair")
    allowed = common if mode == "glob" else common | {
        "retained_indices", "retained_coordinates", "shape_hint", "contact_hint"}
    required = common if mode == "glob" else common | {"retained_indices", "retained_coordinates"}
    if set(data) - allowed or not required <= set(data):
        raise ValueError("unexpected, conflicting or missing conditioning fields")
    if mode == "repair" and any(data.get(key) is not None for key in ("shape_hint", "contact_hint")):
        raise ValueError("shape and contact hints are not supported")
    targets = _coordinates(data["target_coordinates"], "target_coordinates")
    interface = _indices(data["interface_indices"], len(targets), "interface_indices")
    retained = {}
    if mode == "repair":
        indices = _indices(data["retained_indices"], len(coordinates), "retained_indices")
        if len(indices) == len(coordinates):
            raise ValueError("retained indices must leave a nonempty fragment")
        points = _coordinates(data["retained_coordinates"], "retained_coordinates")
        if len(points) != len(indices):
            raise ValueError("retained indices and coordinates must match")
        retained = dict(zip(indices, points))
    # Validate the entire structural graph, not opaque metadata carrying labels.
    graph = _graph(condition.graph, len(coordinates))
    selected = tuple(targets[i] for i in interface)
    return mode, retained, FlowCondition(graph, {"target_coordinates": selected})


def _repair_basis(coordinates, time, condition):
    x = _coordinates(coordinates, "coordinates")
    t = _time(time)
    mode, retained, selected = _condition(x, condition)
    base = _graph_basis(x, t, selected)
    rows = []
    try:
        for i, row in enumerate(base):
            flag = int(mode == "repair")
            mask = int(i in retained)
            delta = tuple(_finite(retained[i][k] - x[i][k]) for k in range(3)) if mask else (0.0,) * 3
            rows.append(row + (tuple(flag * v for v in row[0]),
                               tuple(flag * v for v in row[1]),
                               tuple(mask * v for v in row[0]),
                               tuple(mask * v for v in row[1]),
                               delta, tuple(t * v for v in delta)))
    except OverflowError:
        raise ValueError("non-finite numerical result") from None
    return tuple(rows)


class RepairConditionalVelocity(GraphConditionalVelocity):
    """Independent 14-weight prototype using the existing flow/integrator API.

    Parameter order is documented in the module docstring. Parameters are zero
    unless provided or initialized using the optional private random seed.
    """

    def __init__(self, parameters=None, *, seed=None):
        if parameters is not None and seed is not None:
            raise ValueError("supply parameters or seed, not both")
        if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int)):
            raise ValueError("seed must be an integer")
        if parameters is None:
            rng = Random(seed) if seed is not None else None
            parameters = [rng.uniform(-0.05, 0.05) for _ in range(_COUNT)] if rng else [0.0] * _COUNT
        self.parameters = parameters

    @property
    def parameters(self):
        return self._parameters

    @parameters.setter
    def parameters(self, values):
        try:
            values = tuple(values)
        except TypeError:
            raise ValueError("parameters must have 14 finite values") from None
        if len(values) != _COUNT:
            raise ValueError("parameters must have 14 finite values")
        self._parameters = tuple(_number(v, "parameter") for v in values)

    def __call__(self, coordinates, time, condition):
        return self._predict(_repair_basis(coordinates, time, condition))

    def validate_start(self, coordinates, condition):
        """Check retained hints against the initial state, not later ODE states."""
        start = _coordinates(coordinates, "start")
        mode, retained, _ = _condition(start, condition)
        if mode == "repair" and any(start[i] != point for i, point in retained.items()):
            raise ValueError("retained coordinates must match the corresponding start rows")

    def loss_and_gradient(self, samples):
        """Equal-sample mean loss and exact gradient for supplied training pairs."""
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
                start = _coordinates(sample.start, "start")
                self.validate_start(start, sample.condition)
                position = linear_path(start, sample.endpoint, sample.time)
                reference = target_velocity(start, sample.endpoint)
                features = _repair_basis(position, sample.time, sample.condition)
                prediction = self._predict(features)
                losses.append(flow_matching_loss(prediction, start, sample.endpoint))
                denominator = 3 * len(position)
                gradients.append(tuple(_finite(fsum(
                    (2.0 * ((pred[k] - ref[k]) / denominator)) * row[j][k]
                    for row, pred, ref in zip(features, prediction, reference)
                    for k in range(3))) for j in range(_COUNT)))
            count = len(samples)
            return (_finite(fsum(v / count for v in losses)),
                    tuple(_finite(fsum(g[j] / count for g in gradients)) for j in range(_COUNT)))
        except OverflowError:
            raise ValueError("non-finite numerical result") from None
