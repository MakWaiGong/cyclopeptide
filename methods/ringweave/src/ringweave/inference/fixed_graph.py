"""Explicit fixed-graph inference orchestration, without a built-in model.

Graph admission and condition validation are caller-supplied policies, not
proofs of chemical or structural validity. The velocity determines which parts
of the supplied condition it actually uses. In particular, this orchestration
does not add chirality, full-target encoding, trained weights, or guarantees
about model quality, template provenance, geometry, or binding.
"""

from copy import deepcopy

from ringweave.flow.core import FlowCondition, _coordinates, integrate
from ringweave.flow.training_data import _graph
from ..chemistry.coordinates import BoundCoordinates


def generate_fixed_graph(*, graph, start, condition_data, velocity, steps, method,
                         graph_admission, condition_validator):
    """Integrate caller-supplied starts and return coordinates bound to a graph.

    All arguments are required. ``graph_admission(graph)`` must return a Python
    bool accepting the expanded atom graph before integration.
    ``condition_validator(start, condition)`` must return a Python bool and is
    responsible for validating the whole condition against the start, including
    any retained-coordinate contract. A false result rejects the request;
    exceptions from callbacks propagate. Both callbacks must be trusted and
    must not mutate their arguments or any external state. Their arguments are
    copied, and graph mutations on those copies are rejected, but arbitrary
    condition-data mutations and indirect side effects are not detected or
    rolled back. Deepcopy itself can execute caller-defined code and is not a
    security boundary. Concurrent mutation is not supported.

    Existing validators cannot be passed directly without a caller-written
    adapter: ``admit_unit_graph`` requires a UnitGraph and additional inputs,
    and returns an AdmissionResult; ``validate_atom_graph`` returns an
    RDKitValidationResult, not a bool. An adapter must explicitly interpret the
    result and ensure that any separately admitted unit graph expands to this
    exact atom graph. The AtomGraph alone cannot authenticate its templates or
    connection provenance. Similarly, ``RepairConditionalVelocity.validate_start``
    returns None on success rather than a bool; a condition validator using it
    must adapt its return contract while allowing validation exceptions to pass.

    The existing integrator also invokes ``velocity.validate_start`` when
    present. It integrates every coordinate, including retained atoms, and does
    not check endpoint geometry. Rows are assumed to be in graph atom order;
    binding cannot authenticate that assumption, the coordinate frame, or units.
    """
    coordinates = _coordinates(start, 'start')
    fixed_graph = _graph(graph, len(coordinates))
    if not callable(velocity):
        raise ValueError('velocity must be callable')
    if type(steps) is not int or steps <= 0:
        raise ValueError('steps must be a positive integer')
    if method not in ('euler', 'rk4'):
        raise ValueError("method must be 'euler' or 'rk4'")
    if not callable(graph_admission) or not callable(condition_validator):
        raise ValueError('graph_admission and condition_validator must be callable')

    condition = FlowCondition(fixed_graph, deepcopy(condition_data))
    graph_for_admission = deepcopy(fixed_graph)
    admitted = graph_admission(graph_for_admission)
    if graph_for_admission != fixed_graph:
        raise ValueError('graph_admission must not mutate the graph')
    if type(admitted) is not bool:
        raise ValueError('graph_admission must return a bool')
    if not admitted:
        raise ValueError('graph admission rejected the graph')

    condition_for_validation = deepcopy(condition)
    valid = condition_validator(coordinates, condition_for_validation)
    if condition_for_validation.graph != fixed_graph:
        raise ValueError('condition_validator must not mutate the graph')
    if type(valid) is not bool:
        raise ValueError('condition_validator must return a bool')
    if not valid:
        raise ValueError('condition validation rejected the request')

    endpoint = integrate(coordinates, condition, velocity, steps, method=method)
    return BoundCoordinates(deepcopy(fixed_graph), endpoint)
