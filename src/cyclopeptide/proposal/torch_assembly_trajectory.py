"""Teacher forcing for the explicit two-endpoint assembly policy.

The candidate and terminal callbacks are trusted, deterministic and pure; their
acceptance is conditional, not proof of chemistry, candidate completeness, data
provenance or absence of information leakage. ``features`` sees only the current
full state and the supplied protein/region, but those inputs and callback
closures can themselves contain future or label-derived information. Callers
must audit them. Callback and hook side effects cannot be rolled back.

The scorer shares its encoder by identity. Training-mode changes are visible to
other users of that encoder; checkpoint loads and optimizer updates elsewhere can
also affect it. Coordinate ownership and do not use the model concurrently.
This function performs no optimizer or checkpoint operation. Scorer binding,
closure-policy and backend limitations remain in force; passing the sampler's
mask does not guarantee that every candidate is representable by the scorer.
In particular, append candidates differing only in the new unit ID receive the
same scorer features. If the caller treats those IDs as distinct, this loss can
supervise either exact action but cannot learn their relative preference. Do not
infer that their future effects or caller-declared equivalence are identical.
"""

from dataclasses import dataclass
from typing import Sequence

import torch

from cyclopeptide.chemistry.subgraph import Endpoint, Unit
from .assembly_proposal import (
    AssemblyProposalCallbacks, StopAssembly, _legal_with_successors, _sequence,
    _terminal, _validate_state,
)
from .backbone_assembly import AppendResidue, AssemblyState, CloseMacrocycle
from .torch_assembly_scorer import TorchAssemblyActionScorer
from .torch_proposal import masked_cross_entropy


@dataclass(frozen=True)
class AssemblyTrajectory:
    """Initial complete state, target action sequence and external context.

    The frozen wrapper does not make caller-provided sequences or context deeply
    immutable. Targets must end in exactly one explicit STOP; actions other than
    STOP may recur at different states.
    """

    initial: AssemblyState
    target_actions: Sequence
    protein: object
    region: object


def _valid_endpoint(endpoint):
    return (type(endpoint) is Endpoint and type(endpoint.unit) is str and
            type(endpoint.port) is str)


def _valid_target(action):
    """Require the field types the scorer expects, without changing values."""
    if type(action) is StopAssembly:
        return True
    if type(action) is AppendResidue:
        unit = action.unit
        return (type(unit) is Unit and type(unit.id) is str and
                type(unit.template) is str and type(unit.stereochemistry) is str and
                type(unit.ports) is tuple and all(type(port) is str for port in unit.ports) and
                type(unit.is_residue) is bool and _valid_endpoint(action.c_endpoint) and
                _valid_endpoint(action.new_endpoint) and type(action.rule) is str)
    if type(action) is CloseMacrocycle:
        return (_valid_endpoint(action.first) and _valid_endpoint(action.second) and
                type(action.rule) is str and type(action.role) is str)
    return False


def _same_target(candidate, target):
    # Dataclass equality alone can accept nested str subclasses or bool/int
    # aliases. Validate both complete structures before equality. This is not
    # an equivalence-key lookup or a canonicalization of endpoint order.
    return (_valid_target(candidate) and type(candidate) is type(target) and
            candidate == target)


def assembly_trajectory_loss(model, trajectories, callbacks, features):
    """Return mean differentiable per-action cross entropy, including STOP.

    ``trajectories`` is a nonempty list or tuple of AssemblyTrajectory values.
    At each step the sampler's candidate order, legality and already-validated
    successors are reused. The target must exactly match a legal candidate;
    equivalence keys are used only by the sampler, not to rewrite labels.
    ``features(state, protein, region)`` returns (type_ids, node_features,
    condition). The scorer receives all legal candidates and an all-True mask;
    callbacks.logits is never called. A chosen STOP gets a fresh terminal check.

    Autograd and at least one trainable parameter are required. Every model
    module runs in training mode, with individual prior flags restored in a
    finally block. Modules overriding train are rejected. A trainable parameter
    need not participate in every forward; a loss without a gradient is rejected.
    These checks do not prove that the loss depends on any trainable model
    parameter: a differentiable caller feature may be the only gradient source.
    A finite forward loss also does not establish finite or nonzero gradients;
    the training caller must inspect them before any optimizer update.
    """
    if type(model) is not TorchAssemblyActionScorer:
        raise ValueError("model must be an exact TorchAssemblyActionScorer")
    if not isinstance(callbacks, AssemblyProposalCallbacks):
        raise ValueError("callbacks must be AssemblyProposalCallbacks")
    if not callable(features):
        raise ValueError("features must be callable")
    if not isinstance(trajectories, (tuple, list)) or not trajectories:
        raise ValueError("trajectories must be a nonempty list or tuple")
    if not torch.is_grad_enabled() or torch.is_inference_mode_enabled():
        raise ValueError("autograd must be enabled")
    if not any(parameter.requires_grad for parameter in model.parameters()):
        raise ValueError("model must have at least one trainable parameter")

    prepared = []
    for trajectory in trajectories:
        if not isinstance(trajectory, AssemblyTrajectory):
            raise ValueError("each trajectory must be an AssemblyTrajectory")
        if type(trajectory.initial) is not AssemblyState:
            raise ValueError("initial must be an exact AssemblyState")
        _validate_state(trajectory.initial)
        targets = _sequence(trajectory.target_actions, "target_actions")
        if not targets:
            raise ValueError("target_actions must include a final STOP")
        for index, target in enumerate(targets):
            if not _valid_target(target):
                raise ValueError("target must be an exact assembly action with exact field types")
            if (type(target) is StopAssembly) != (index == len(targets) - 1):
                raise ValueError("target_actions must end with exactly one STOP")
        prepared.append((trajectory, targets))

    modules = tuple(model.modules())
    if any(getattr(module.train, "__func__", None) is not torch.nn.Module.train
           or getattr(module.train, "__self__", None) is not module
           for module in modules):
        raise ValueError("model modules must not override train()")
    flags = [(module, module.training) for module in modules]
    losses = []
    try:
        torch.nn.Module.train(model, True)
        for trajectory, targets in prepared:
            state = trajectory.initial
            for target in targets:
                actions, successors = _legal_with_successors(
                    state, trajectory.protein, trajectory.region, callbacks)
                indices = [i for i, action in enumerate(actions)
                           if _same_target(action, target)]
                if len(indices) != 1:
                    raise ValueError("target action is not a unique legal candidate")
                index = indices[0]
                mask = torch.ones(len(actions), dtype=torch.bool,
                                  device=model.encoder.type_embedding.weight.device)
                type_ids, node_features, condition = features(
                    state, trajectory.protein, trajectory.region)
                logits = model(state, type_ids, node_features, condition, actions, mask)
                losses.append(masked_cross_entropy(logits, mask, index))
                if type(target) is StopAssembly:
                    if _terminal(state, trajectory.protein, trajectory.region,
                                 callbacks).policy.status != "accepted":
                        raise ValueError("terminal policy rejected the target STOP")
                else:
                    state = successors[index]
        steps = torch.stack(losses)
        # Normalize before reducing, matching the existing trajectory loss;
        # detached scaling bounds accumulation while preserving the gradient.
        wide = steps.to(torch.float64)
        scale = wide.detach().max().clamp_min(1.0)
        loss = ((wide / scale).mean() * scale).to(steps.dtype)
        if not bool(torch.isfinite(loss)):
            raise ValueError("trajectory loss exceeds finite range")
        if not loss.requires_grad:
            raise ValueError("loss has no gradient")
        return loss
    finally:
        for module, training in flags:
            module.training = training
