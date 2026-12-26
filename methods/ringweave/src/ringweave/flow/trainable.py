"""A small trainable equivariant linear flow, not a molecular network.

The condition must be ``FlowCondition(graph, {'target_coordinates': P})``,
where P is a nonempty M x 3 set of coordinates. The graph is deliberately not
used; this prototype has no atom types, bonds, interface or chemistry. For each
peptide atom x, it averages over target atoms p the four vector features
``p-x``, ``t*(p-x)``, ``(p-x)/sqrt(1+|p-x|^2)``, and
``t*(p-x)/sqrt(1+|p-x|^2)``. The radial feature is differentiable also
at coincidence. Parameters are four shared
scalars. These features are translation invariant and rotation equivariant.

Samples are supplied as paired starts and endpoints with a fixed time. Loss is
mean per-sample 3N-normalized squared velocity error; sample sizes may differ.
Only deterministic full-batch gradient descent is implemented. No molecular
validity, training data provenance, or real-world performance is implied.
"""

from dataclasses import dataclass
from math import fsum, hypot, isfinite
from random import Random
from collections.abc import Mapping

from .core import (FlowCondition, _coordinates, _number, _time,
                   flow_matching_loss, linear_path, target_velocity)


@dataclass(frozen=True)
class TrainingSample:
    """Paired start/end coordinates, fixed generation time and condition."""
    start: object
    endpoint: object
    time: float
    condition: FlowCondition


def _finite(value):
    if not isfinite(value):
        raise ValueError("non-finite numerical result")
    return value


def _basis(coordinates, time, condition):
    x = _coordinates(coordinates, "coordinates")
    t = _time(time)
    if not isinstance(condition, FlowCondition) or not isinstance(condition.data, Mapping):
        raise ValueError("condition.data must contain target_coordinates")
    if "target_coordinates" not in condition.data:
        raise ValueError("condition.data must contain target_coordinates")
    targets = _coordinates(condition.data["target_coordinates"], "target_coordinates")
    result = []
    try:
        for point in x:
            # hypot is stable for large finite components; reject unrepresentable
            # relative coordinates instead of propagating inf or NaN.
            differences = [tuple(_finite(p[k] - point[k]) for k in range(3))
                           for p in targets]
            radial = []
            for d in differences:
                scale = max(1.0, *(abs(v) for v in d))
                norm = hypot(1.0 / scale, *(v / scale for v in d))
                radial.append(tuple(_finite((v / scale) / norm) for v in d))
            mean_d = tuple(_finite(fsum(d[k] / len(targets) for d in differences))
                           for k in range(3))
            mean_r = tuple(_finite(fsum(d[k] / len(targets) for d in radial))
                           for k in range(3))
            result.append((mean_d, tuple(t * v for v in mean_d),
                           mean_r, tuple(t * v for v in mean_r)))
    except OverflowError:
        raise ValueError("non-finite numerical result") from None
    return tuple(result)


class LinearConditionalVelocity:
    """Four shared scalars; callable with the existing integrate signature.

    Explicit parameters default to zero. Alternatively seed initializes four
    independent uniform(-0.05, 0.05) scalars using a private RNG.
    """
    def __init__(self, parameters=None, *, seed=None):
        if parameters is not None and seed is not None:
            raise ValueError("supply parameters or seed, not both")
        if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int)):
            raise ValueError("seed must be an integer")
        if parameters is None:
            rng = Random(seed) if seed is not None else None
            parameters = [rng.uniform(-0.05, 0.05) for _ in range(4)] if rng else [0.0] * 4
        self.parameters = parameters

    @property
    def parameters(self):
        return self._parameters

    @parameters.setter
    def parameters(self, values):
        try:
            values = tuple(values)
        except TypeError:
            raise ValueError("parameters must have four finite values") from None
        if len(values) != 4:
            raise ValueError("parameters must have four finite values")
        self._parameters = tuple(_number(v, "parameter") for v in values)

    def __call__(self, coordinates, time, condition):
        basis = _basis(coordinates, time, condition)
        try:
            return tuple(tuple(_finite(fsum(w * features[j][k]
                                             for j, w in enumerate(self.parameters)))
                               for k in range(3)) for features in basis)
        except (OverflowError, ValueError):
            raise ValueError("non-finite numerical result") from None

    def loss_and_gradient(self, samples):
        """Return equal-sample mean loss and analytical parameter gradient."""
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
                features = _basis(position, sample.time, sample.condition)
                prediction = tuple(tuple(_finite(fsum(w * row[j][k]
                                                       for j, w in enumerate(self.parameters)))
                                         for k in range(3)) for row in features)
                losses.append(flow_matching_loss(prediction, sample.start, sample.endpoint))
                denominator = 3 * len(position)
                gradient = tuple(_finite(fsum(
                    (2.0 * ((pred[k] - ref[k]) / denominator)) * row[j][k]
                    for row, pred, ref in zip(features, prediction, reference)
                    for k in range(3))) for j in range(4))
                gradients.append(gradient)
            count = len(samples)
            loss = _finite(fsum(v / count for v in losses))
            grad = tuple(_finite(fsum(g[j] / count for g in gradients)) for j in range(4))
            return loss, grad
        except OverflowError:
            raise ValueError("non-finite numerical result") from None

    def step(self, samples, learning_rate):
        """One full batch update; return pre-update loss, reject nonfinite updates."""
        rate = _number(learning_rate, "learning_rate")
        if rate <= 0:
            raise ValueError("learning_rate must be positive")
        loss, gradient = self.loss_and_gradient(samples)
        updated = tuple(_number(w - rate * g, "updated parameter")
                        for w, g in zip(self.parameters, gradient))
        self.parameters = updated
        return loss
