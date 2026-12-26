"""Experimental same-call assembly sampling, generation and clash bridge.

The target, interface, callback semantics, preparation inputs and their lack of
leakage are caller declarations. Callbacks and preparation must be pure and
trusted, and concurrent mutation is unsupported. Snapshots detect some ordinary
changes; they do not authenticate provenance, detect a change later undone, or
provide a security boundary against hostile objects. Effects on the caller's RNG,
model, sink and other external objects are not rolled back.

Only the projected interface is passed to sampling and preparation. The clash
bridge receives the full declared target snapshot, creates another projection,
uses its interface for the pipeline and its full snapshot for clash diagnostics.
The pipeline independently projects its target again before constructing its
condition; those interface values are separately copied, not identical objects.
The standard adapter encodes selected interface coordinate, element and residue
rows for model tensors. Results, closures, hooks and other caller-controlled paths
can still expose full-target data; these interfaces do not prove absence of
leakage. Before sampling, target projection and proposal inputs are checked by
their respective operations; three-dimensional generation inputs, row IDs,
radii and other clash arguments are checked only if the downstream bridge is
reached. A failed proposal therefore does not establish that those later inputs
are valid.

Consistency checks before and after each downstream semantic callback traverse
the state and full projection, including non-interface target rows. For E edges,
their additional work scales with E times the sizes of those structures; full
proposal-history comparisons also occur at preparation and downstream boundaries.
No performance measurement is implied.
"""

from copy import deepcopy
from dataclasses import dataclass, fields, is_dataclass

from ..proposal.assembly_proposal import (
    AssemblyProposalCallbacks,
    AssemblyProposalResult,
    AssemblyProposalStatus,
    AssemblyProposalStep,
    StopAssembly,
    propose_assembly,
)
from .assembly_chiral_clash import run_assembly_chiral_with_clash
from .target_interface import project_target_interface


@dataclass(frozen=True, slots=True)
class PreparedSampledAssembly:
    """Fresh caller declarations for the sampled state, not independent review.

    ``generation_args`` is an exact dict. Its model, sink, coordinate, reviewed
    graph, stereo and other values are supplied by the caller and are not derived
    or validated as scientific evidence here. The dict is shallow-copied before
    injection; the remaining references and their side effects remain caller-owned.
    """

    generation_args: dict
    candidate_bindings: object
    candidate_radii: object


@dataclass(frozen=True, slots=True)
class SampledAssemblyResult:
    """Original proposal and projection plus an optional downstream result.

    ``proposal_not_success`` preserves the sampler's particular failure status.
    ``downstream_returned`` means only that the downstream operation returned;
    rejection, unknown outcomes and unevaluated clashes remain in that object.
    ``state_snapshot``, ``projection_snapshot`` and ``proposal_snapshot`` are
    independently copied values created during this call; a failure-state snapshot
    is not a terminal validation. They do not authenticate the declarations or
    prevent mutation.
    """

    stage: str
    proposal: object
    projection: object
    downstream: object
    state_snapshot: object = None
    projection_snapshot: object = None
    proposal_snapshot: object = None


class SampledAssemblyError(RuntimeError):
    """Failure with original evidence and an independently copied state witness.

    ``stage`` identifies projection, snapshot_before_proposal, proposal,
    snapshot_after_proposal, proposal_validation, snapshot_proposal_state,
    snapshot_before_prepare, prepare, snapshot_after_prepare, prepare_validation,
    downstream, or downstream_postcheck. ``state_snapshot`` is the latest
    independent state copy successfully created, initially of the supplied
    initial state and then of the returned proposal's final state. An input can be
    invalid when its initial copy is created; a failed proposal's final state is
    not thereby terminally accepted.
    Projection, interface and complete proposal copies are retained when available.
    The original proposal/projection references may have changed; the copies are
    independent consistency aids, not authenticated or tamper-proof evidence.
    If a check after downstream return fails, ``downstream`` retains that completed
    return object; it is otherwise None. ``cause`` aliases Python's ``__cause__``;
    a downstream error retains its own cause chain. No partial proposal history is
    available if the sampler itself raises. Not all caller-provided inputs such as
    row IDs, radii and comparison are stored in this error; the caller must retain
    them. A downstream AssemblyChiralClashError may carry its own input evidence.
    """

    def __init__(self, stage, proposal, projection, prepared, state_snapshot,
                 projection_snapshot, interface_snapshot, proposal_snapshot, downstream):
        super().__init__(f'sampled assembly bridge failed during {stage}')
        self.stage = stage
        self.proposal = proposal
        self.projection = projection
        self.prepared = prepared
        self.state_snapshot = state_snapshot
        self.projection_snapshot = projection_snapshot
        self.interface_snapshot = interface_snapshot
        self.proposal_snapshot = proposal_snapshot
        self.downstream = downstream

    @property
    def cause(self):
        return self.__cause__


_SEMANTIC_NAMES = ('edge_semantics', 'graph_semantics', 'backbone_direction')
_RESERVED_GENERATION_ARGS = frozenset(
    ('state', 'target', 'edge_semantics', 'graph_semantics', 'backbone_direction')
)


def _same_typed_value(left, right):
    """Compare known record fields recursively, without bool/int type folding.

    This is value comparison rather than bitwise comparison (e.g. signed zero is
    equal); custom equality/deepcopy methods are trusted, not adversarially tested.
    """
    if type(left) is not type(right):
        return False
    if is_dataclass(left) and not isinstance(left, type):
        return all(_same_typed_value(getattr(left, item.name), getattr(right, item.name))
                   for item in fields(left))
    if isinstance(left, (tuple, list)):
        return (len(left) == len(right) and
                all(_same_typed_value(a, b) for a, b in zip(left, right)))
    return bool(left == right)


def _copy_witness(value, name):
    copied = deepcopy(value)
    if is_dataclass(value) and not isinstance(value, type) and copied is value:
        raise ValueError(f'{name} deepcopy did not produce an independent record')
    if not _same_typed_value(value, copied):
        raise ValueError(f'{name} differs from its copied value')
    return copied


def _check_projection(projection, interface, projection_snapshot, interface_snapshot):
    if projection.interface is not interface:
        raise ValueError('the projected interface object changed')
    if not _same_typed_value(projection, projection_snapshot):
        raise ValueError('the target projection changed')
    if not _same_typed_value(interface, interface_snapshot):
        raise ValueError('the projected interface changed')


def _check_callbacks(callbacks, semantic_callbacks):
    if semantic_callbacks is None or any(
            getattr(callbacks, name) is not callback
            for name, callback in zip(_SEMANTIC_NAMES, semantic_callbacks)):
        raise ValueError('the sampled semantic callbacks changed')


def _check_success(proposal):
    """Check evidence only from this sampler invocation, without implying chemistry."""
    if (type(proposal.actions) is not tuple or not proposal.actions or
            type(proposal.steps) is not tuple or not proposal.steps):
        raise ValueError('successful proposal must have a recorded final step')
    step = proposal.steps[-1]
    if (type(proposal.actions[-1]) is not StopAssembly or
            type(step) is not AssemblyProposalStep or
            type(step.selected) is not StopAssembly):
        raise ValueError('successful proposal must end with an exact sampled STOP')
    terminal = proposal.terminal_check
    if (step.state is not proposal.state or terminal is None or
            terminal.state is not proposal.state or terminal.policy.status != 'accepted'):
        raise ValueError('successful proposal lacks the same-state accepted terminal check')


def run_sampled_assembly_chiral_with_clash(
    *, initial, target, callbacks, rng, max_steps, prepare, target_row_ids,
    target_radii, tolerance, comparison, cross_binding,
):
    """Sample an explicit STOP, prepare caller declarations, and run downstream.

    ``prepare(state, interface)`` is called only for this call's validated
    sampler SUCCESS. It must return an exact ``PreparedSampledAssembly``; its
    exact ``generation_args`` dict must omit state, target and all three semantic
    callbacks. Those are bound by this function, which uses the same sampled
    state, interface object and semantic callback identities for the pipeline's
    independent terminal recheck. Graph/order/roles arguments are checked by
    type-sensitive values before forwarding to the sampled callbacks.

    Sampling does not insert STOP, retry or supply a partial history on exception.
    Ordinary exceptions are wrapped with their original cause and the latest
    available evidence. Control-flow BaseException subclasses propagate unchanged;
    side effects are not rolled back on either path. No checks run during exception
    handling, so a later comparison cannot replace an earlier callback exception.
    Neither sampling acceptance nor a downstream return is a scientific success.
    """
    stage = 'projection'
    proposal = projection = prepared = downstream = None
    state_snapshot = projection_snapshot = interface_snapshot = proposal_snapshot = None
    try:
        projection = project_target_interface(target)
        interface = projection.interface

        stage = 'snapshot_before_proposal'
        projection_snapshot = _copy_witness(projection, 'projection')
        interface_snapshot = _copy_witness(interface, 'interface')
        if not _same_typed_value(projection_snapshot.interface, interface_snapshot):
            raise ValueError('projection and interface witnesses disagree')
        state_snapshot = _copy_witness(initial, 'initial state')
        initial_snapshot = state_snapshot
        # Let the real sampler report invalid callback types. For valid callback
        # containers record the exact three semantic callables before sampling.
        semantic_callbacks = (tuple(getattr(callbacks, name) for name in _SEMANTIC_NAMES)
                              if isinstance(callbacks, AssemblyProposalCallbacks) else None)

        stage = 'proposal'
        proposal = propose_assembly(initial, interface, None, callbacks, rng, max_steps)

        stage = 'snapshot_after_proposal'
        if not _same_typed_value(initial, initial_snapshot):
            raise ValueError('the initial state changed during sampling')
        _check_projection(projection, interface, projection_snapshot, interface_snapshot)
        _check_callbacks(callbacks, semantic_callbacks)

        stage = 'proposal_validation'
        if type(proposal) is not AssemblyProposalResult:
            raise TypeError('sampler must return an exact AssemblyProposalResult')
        status = proposal.status
        if type(status) is not AssemblyProposalStatus:
            raise ValueError('sampler returned an invalid proposal status')
        not_success = status in (AssemblyProposalStatus.NO_LEGAL_ACTIONS,
                                 AssemblyProposalStatus.MAX_STEPS,
                                 AssemblyProposalStatus.STOP_REVALIDATION_FAILED)
        if not not_success:
            if status is not AssemblyProposalStatus.SUCCESS:
                raise ValueError('sampler returned an unknown proposal status')
            _check_success(proposal)
        state = proposal.state
        stage = 'snapshot_proposal_state' if not_success else 'snapshot_before_prepare'
        proposal_snapshot = _copy_witness(proposal, 'proposal')
        state_snapshot = _copy_witness(state, 'final proposal state')
        if not_success:
            return SampledAssemblyResult('proposal_not_success', proposal, projection,
                                         None, state_snapshot, projection_snapshot,
                                         proposal_snapshot)

        stage = 'prepare'
        prepared = prepare(state, interface)

        stage = 'snapshot_after_prepare'
        if proposal.state is not state:
            raise ValueError('the sampled state object changed')
        prepared_state_snapshot = _copy_witness(state, 'prepared state')
        prepared_interface_snapshot = _copy_witness(interface, 'prepared interface')
        if not _same_typed_value(prepared_state_snapshot, state_snapshot):
            raise ValueError('the sampled state changed during preparation')
        if not _same_typed_value(prepared_interface_snapshot, interface_snapshot):
            raise ValueError('the interface changed during preparation')
        if not _same_typed_value(proposal, proposal_snapshot):
            raise ValueError('the proposal changed during preparation')
        _check_projection(projection, interface, projection_snapshot, interface_snapshot)
        _check_callbacks(callbacks, semantic_callbacks)

        stage = 'prepare_validation'
        if type(prepared) is not PreparedSampledAssembly:
            raise TypeError('prepare must return an exact PreparedSampledAssembly')
        if type(prepared.generation_args) is not dict:
            raise TypeError('generation_args must be an exact dict')
        if any(key in prepared.generation_args for key in _RESERVED_GENERATION_ARGS):
            raise ValueError('generation_args contains an orchestrator-reserved key')
        generation_args = prepared.generation_args.copy()
        edge_callback, graph_callback, direction_callback = semantic_callbacks

        def check_bound_inputs():
            if proposal.state is not state or not _same_typed_value(state, state_snapshot):
                raise ValueError('the sampled state changed before or during revalidation')
            _check_projection(projection, interface, projection_snapshot, interface_snapshot)
            _check_callbacks(callbacks, semantic_callbacks)

        def edge_semantics(first_unit, first_port, second_unit, second_port, rule, role):
            check_bound_inputs()
            answer = edge_callback(state, first_unit, first_port, second_unit,
                                   second_port, rule, role, interface, None)
            check_bound_inputs()
            return answer

        def graph_semantics(graph, roles):
            check_bound_inputs()
            if (not _same_typed_value(graph, state.graph) or
                    not _same_typed_value(roles, state.roles)):
                raise ValueError('graph or roles differ from the sampled state')
            answer = graph_callback(state, interface, None)
            check_bound_inputs()
            return answer

        def backbone_direction(graph, order, roles):
            check_bound_inputs()
            if (not _same_typed_value(graph, state.graph) or
                    not _same_typed_value(order, state.n_to_c_unit_ids) or
                    not _same_typed_value(roles, state.roles)):
                raise ValueError('graph, order or roles differ from the sampled state')
            answer = direction_callback(state, interface, None)
            check_bound_inputs()
            return answer

        generation_args.update(state=state, edge_semantics=edge_semantics,
                               graph_semantics=graph_semantics,
                               backbone_direction=backbone_direction)
        stage = 'downstream'
        downstream = run_assembly_chiral_with_clash(
            target=projection.target_snapshot, generation_args=generation_args,
            candidate_bindings=prepared.candidate_bindings, target_row_ids=target_row_ids,
            target_radii=target_radii, candidate_radii=prepared.candidate_radii,
            tolerance=tolerance, comparison=comparison, cross_binding=cross_binding)
        stage = 'downstream_postcheck'
        check_bound_inputs()
        if not _same_typed_value(proposal, proposal_snapshot):
            raise ValueError('the proposal changed during downstream execution')
        return SampledAssemblyResult('downstream_returned', proposal, projection,
                                     downstream, state_snapshot, projection_snapshot,
                                     proposal_snapshot)
    except Exception as exc:
        raise SampledAssemblyError(stage, proposal, projection, prepared, state_snapshot,
                                   projection_snapshot, interface_snapshot,
                                   proposal_snapshot, downstream) from exc


__all__ = ('PreparedSampledAssembly', 'SampledAssemblyResult', 'SampledAssemblyError',
           'run_sampled_assembly_chiral_with_clash')
