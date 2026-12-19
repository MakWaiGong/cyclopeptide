"""Distance-only coarse fragment placement, not a molecular model.

Coordinates and target distances are in angstroms. Each constraint is a triple
(index, index, distance): seam indexes (new, inherited), shape indexes two
*distinct* new atoms, and contact indexes (new, target). All indices are local
zero-based indices into their respective input coordinate arrays. Targets and
inherited coordinates are fixed; only new coordinates are optimized.

The objective is sum_g weight_g * sum_(i,j,d) (s_eps(|x_i-x_j|)
- s_eps(d))**2, where s_eps(r)=sqrt(r*r+epsilon*epsilon). Epsilon is in
angstroms and ensures an everywhere differentiable objective, including at
coincident points. A coincident pair has zero gradient, even when its target is
nonzero: no arbitrary direction is invented. Residual reporting instead uses
ordinary distances. Weights are explicit, nonnegative and dimensionless, so
the objective has units angstrom squared.

This is a local soft-distance prototype: it cannot distinguish mirror images,
does not model stereochemistry, and cannot guarantee ring closure, chemical
validity, a global optimum, or a realistic molecular structure. Inherited
coordinates are frozen only in this coarse placement, not necessarily in any
subsequent flow. Caller must supply chemically meaningful mapping and targets.
"""

from dataclasses import dataclass
from math import fsum, hypot, isfinite

from .core import _coordinates, _number


def _constraints(value, nfirst, nsecond, name, *, distinct=False):
    if isinstance(value, (str, bytes, dict)):
        raise ValueError(f"{name} must be a sequence of triples")
    try:
        rows = tuple(value)
    except TypeError:
        raise ValueError(f"{name} must be a sequence of triples") from None
    result = []
    for row in rows:
        if isinstance(row, (str, bytes, dict)):
            raise ValueError(f"{name} must contain triples")
        try:
            row = tuple(row)
        except TypeError:
            raise ValueError(f"{name} must contain triples") from None
        if len(row) != 3:
            raise ValueError(f"{name} must contain triples")
        i, j, distance = row
        if type(i) is not int or type(j) is not int or not (0 <= i < nfirst and 0 <= j < nsecond):
            raise ValueError(f"{name} indices must be integers in range")
        if distinct and i == j:
            raise ValueError("shape indices must refer to distinct new atoms")
        d = _number(distance, f"{name} distance")
        if d < 0:
            raise ValueError(f"{name} distances must be nonnegative")
        result.append((i, j, d))
    return tuple(result)


def _nonnegative(value, name):
    value = _number(value, name)
    if value < 0:
        raise ValueError(f"{name} must be nonnegative")
    return value


class PlacementProblem:
    """Validated copied input coordinates and constraints for placement.

    ``seam``, ``shape``, ``contact`` may be empty. All three weights must be
    explicitly supplied. An empty target list is allowed only when no contact
    references it. Invalid constraints are rejected even when their weight is 0.
    """

    def __init__(self, inherited, initial_new, *, seam, shape, target=(), contact=(),
                 seam_weight, shape_weight, contact_weight, epsilon=1e-8):
        self.inherited = _coordinates(inherited, "inherited")
        self.initial_new = _coordinates(initial_new, "initial_new")
        if isinstance(target, (str, bytes, dict)):
            raise ValueError("target must be a sequence of coordinates")
        try:
            targets = tuple(target)
        except TypeError:
            raise ValueError("target must be a sequence of coordinates") from None
        self.target = _coordinates(targets, "target") if targets else ()
        self.seam = _constraints(seam, len(self.initial_new), len(self.inherited), "seam")
        self.shape = _constraints(shape, len(self.initial_new), len(self.initial_new), "shape", distinct=True)
        self.contact = _constraints(contact, len(self.initial_new), len(self.target), "contact")
        self.weights = tuple(_nonnegative(w, name) for w, name in (
            (seam_weight, "seam_weight"), (shape_weight, "shape_weight"),
            (contact_weight, "contact_weight")))
        self.epsilon = _number(epsilon, "epsilon")
        if self.epsilon <= 0:
            raise ValueError("epsilon must be positive")

    def evaluate(self, new):
        """Return (objective, analytic gradient), with gradient shape N x 3.

        The returned gradient differentiates the smoothed objective above;
        a zero-weight group contributes exactly zero, including its gradient.
        """
        x = _coordinates(new, "new")
        if len(x) != len(self.initial_new):
            raise ValueError("new atom count must match initial_new")
        grad = [[0.0] * 3 for _ in x]
        terms = []
        try:
            for constraints, fixed, weight in zip(
                    (self.seam, self.shape, self.contact),
                    (self.inherited, x, self.target), self.weights):
                if weight == 0:
                    continue
                for i, j, d in constraints:
                    delta = tuple(x[i][k] - fixed[j][k] for k in range(3))
                    r = hypot(*delta, self.epsilon)
                    residual = r - hypot(d, self.epsilon)
                    terms.append(weight * residual * residual)
                    coefficient = 2.0 * weight * residual / r
                    for k in range(3):
                        contribution = coefficient * delta[k]
                        grad[i][k] += contribution
                        if constraints is self.shape:
                            grad[j][k] -= contribution
            loss = fsum(terms)
            result = tuple(tuple(row) for row in grad)
        except (OverflowError, ValueError, ZeroDivisionError):
            raise ValueError("non-finite numerical result") from None
        if not isfinite(loss) or any(not isfinite(v) for row in result for v in row):
            raise ValueError("non-finite numerical result")
        return loss, result

    def residuals(self, new):
        """Maximum absolute unsmoothed distance error per group, including zero weights."""
        x = _coordinates(new, "new")
        if len(x) != len(self.initial_new):
            raise ValueError("new atom count must match initial_new")
        result = {}
        try:
            for name, constraints, fixed in (("seam", self.seam, self.inherited),
                                              ("shape", self.shape, x),
                                              ("contact", self.contact, self.target)):
                errors = [abs(hypot(*(x[i][k] - fixed[j][k] for k in range(3))) - d)
                          for i, j, d in constraints]
                if any(not isfinite(v) for v in errors):
                    raise ValueError("non-finite numerical result")
                result[name] = max(errors, default=0.0)
        except OverflowError:
            raise ValueError("non-finite numerical result") from None
        return result


@dataclass(frozen=True)
class PlacementResult:
    new_coordinates: tuple
    inherited_coordinates: tuple
    initial_loss: float
    final_loss: float
    iterations: int
    status: str
    gradient_norm: float
    max_residuals: dict
    active_max_residual: float
    coincident_active_pairs: int


def place_fragment(problem, *, max_iterations=1000, gradient_tolerance=1e-8,
                   residual_tolerance=1e-4, initial_step=1.0, max_backtracks=60):
    """Deterministic steepest descent with Armijo backtracking.

    Stop when the Euclidean gradient norm is <= gradient_tolerance (units Å),
    max_iterations accepted steps have occurred, or a finite decreasing step
    cannot be found in max_backtracks trials. A gradient stop is called
    ``converged`` only if every *active* unsmoothed residual is at most
    residual_tolerance (Å); otherwise it is ``stationary_with_residual``.
    This status flags but does not prove conflict or infeasibility. Coincident
    active pairs are counted so stationary degenerate cases are visible.
    An empty active constraint set converges trivially. Input is never mutated.
    """
    if not isinstance(problem, PlacementProblem):
        raise ValueError("problem must be a PlacementProblem")
    if type(max_iterations) is not int or max_iterations < 0:
        raise ValueError("max_iterations must be a nonnegative integer")
    if type(max_backtracks) is not int or max_backtracks < 1:
        raise ValueError("max_backtracks must be a positive integer")
    gt = _nonnegative(gradient_tolerance, "gradient_tolerance")
    rt = _nonnegative(residual_tolerance, "residual_tolerance")
    step0 = _number(initial_step, "initial_step")
    if step0 <= 0:
        raise ValueError("initial_step must be positive")
    x = problem.initial_new
    loss, gradient = problem.evaluate(x)
    initial_loss = loss
    iterations = 0
    while True:
        norm = hypot(*(v for row in gradient for v in row))
        if not isfinite(norm):
            raise ValueError("non-finite numerical result")
        if norm <= gt:
            status = "gradient_stop"
            break
        if iterations >= max_iterations:
            status = "max_iterations"
            break
        step = step0
        accepted = False
        for _ in range(max_backtracks):
            candidate = tuple(tuple(x[i][k] - step * gradient[i][k] for k in range(3))
                              for i in range(len(x)))
            try:
                trial_loss, trial_gradient = problem.evaluate(candidate)
            except ValueError:
                step *= 0.5
                continue
            # Strict decrease prevents false progress due to floating-point rounding.
            if trial_loss < loss and trial_loss <= loss - 1e-4 * step * norm * norm:
                x, loss, gradient = candidate, trial_loss, trial_gradient
                accepted = True
                iterations += 1
                break
            step *= 0.5
        if not accepted:
            status = "line_search_failed"
            break
    residuals = problem.residuals(x)
    active = max((residuals[name] for name, weight in zip(
        ("seam", "shape", "contact"), problem.weights) if weight > 0), default=0.0)
    if status == "gradient_stop":
        status = "converged" if active <= rt else "stationary_with_residual"
    coincident = sum(1 for constraints, fixed, weight in zip(
        (problem.seam, problem.shape, problem.contact),
        (problem.inherited, x, problem.target), problem.weights) if weight > 0
        for i, j, _ in constraints if x[i] == fixed[j])
    return PlacementResult(x, problem.inherited, initial_loss, loss, iterations,
                           status, norm, residuals, active, coincident)
