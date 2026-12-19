"""Differentiable teacher forcing over caller-supplied graph trajectories.

This module does not establish chemical validity, data provenance or the absence
of information leakage. Candidates, legality, transitions and complete-graph
validation are supplied through ProposalCallbacks, with the same contracts as
``graph.legal_actions``. Its ``logits`` callback is unused. ``features`` receives
only (current_graph, protein, region), and returns (type_ids, node_features,
condition) for the model. Callers must ensure every callback and input, including
closure state, excludes clean final structures, future actions and label-derived
features; this cannot be verified from tensors. Callers also own chemistry and
real-data validity. Callbacks must be deterministic, side-effect free and must
not mutate inputs or the model. Do not use the model concurrently.

The loss is the sum of step cross-entropies divided by the total number of
steps across all trajectories, including each STOP. No graph is silently
skipped. Candidate actions must be unique within a state, but an action may
legitimately recur in different states. No optimizer step is performed here.
"""

from dataclasses import dataclass
from collections.abc import Sequence

import torch

from .graph import ProposalCallbacks, _complete, _graph, _hashable, _sequence, legal_actions
from .torch_proposal import Action, TorchGraphProposal, masked_cross_entropy


@dataclass(frozen=True)
class Trajectory:
    """Initial graph, ordered target actions, and explicit external context."""
    initial: object
    target_actions: Sequence
    protein: object
    region: object


def trajectory_loss(model, trajectories, callbacks, features):
    """Return the differentiable mean per-action loss, including final STOP.

    ``trajectories`` is a nonempty list/tuple of Trajectory. Each target is
    scored on its current graph before a non-STOP transition is applied. Only
    Action(0, None) is STOP. Its occurrence must be unique and last. A STOP is
    legal only if the shared legality function and complete validator accept it.
    Candidate order is preserved for both logits and targets.

    All model modules run with training=True, and their original individual
    training flags are restored even on failure. As with the inference adapter,
    modules overriding train() are rejected; hooks/callbacks can have unrelated
    side effects that this function does not undo. Autograd must be enabled.
    A model parameter must require gradients, but that does not guarantee that
    a trainable parameter participates in every model forward pass.
    """
    if not isinstance(model, TorchGraphProposal):
        raise ValueError("model must be a TorchGraphProposal")
    if not isinstance(callbacks, ProposalCallbacks):
        raise ValueError("callbacks must be ProposalCallbacks")
    if (type(callbacks.stop_action) is not Action or
            type(callbacks.stop_action.category) is not int or
            callbacks.stop_action != Action(0, None)):
        raise ValueError("stop_action must be Action(0, None)")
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
        if not isinstance(trajectory, Trajectory):
            raise ValueError("each trajectory must be a Trajectory")
        _graph(trajectory.initial)
        targets = _sequence(trajectory.target_actions, "target_actions")
        if not targets:
            raise ValueError("target_actions must include a final stop")
        for index, target in enumerate(targets):
            # bool compares equal to int in Python, but the model explicitly
            # rejects bool categories and pointers. Do not let such targets
            # alias a legal Action when locating the supervised label.
            if (type(target) is not Action or type(target.category) is not int or
                    (target.pointer is not None and type(target.pointer) is not int)):
                raise ValueError("target must be an Action with integer category and pointer")
            _hashable(target)
            if (target == callbacks.stop_action) != (index == len(targets) - 1):
                raise ValueError("target_actions must end with exactly one stop")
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
            graph = trajectory.initial
            for target in targets:
                # The shared function enforces candidate uniqueness, legality,
                # boolean contracts and complete validation for STOP.
                actions = legal_actions(graph, trajectory.protein, trajectory.region, callbacks)
                # Check before membership/index: an Action subclass can spoof
                # equality and select a different target than its category.
                if any(type(action) is not Action or type(action.category) is not int or
                       (action.pointer is not None and type(action.pointer) is not int)
                       for action in actions):
                    raise ValueError("legal candidates must be exact Action values with integer category and pointer")
                if target not in actions:
                    raise ValueError("target action is not legal")
                mask = torch.ones(len(actions), dtype=torch.bool,
                                  device=model.type_embedding.weight.device)
                type_ids, node_features, condition = features(graph, trajectory.protein, trajectory.region)
                logits = model(graph, type_ids, node_features, condition, actions, mask)
                losses.append(masked_cross_entropy(logits, mask, actions.index(target)))
                if target == callbacks.stop_action:
                    if not _complete(callbacks, graph):
                        raise ValueError("complete graph validation rejected the target")
                else:
                    graph = _graph(callbacks.transition(graph, target))
        steps = torch.stack(losses)
        # Accumulate in float64, and normalize *before* reduction: even a
        # float64 sum of finite losses can overflow. CE is nonnegative; scaling
        # by a detached maximum bounds every term by one without changing the
        # gradient of the resulting mean. Preserve the scorer's output dtype.
        wide = steps.to(torch.float64)
        maximum = wide.detach().max()
        # A lower bound of one avoids an overflowing reciprocal for subnormal
        # losses during backward; the resulting scaled terms remain at most one.
        scale = maximum.clamp_min(1.0)
        loss = ((wide / scale).mean() * scale).to(steps.dtype)
        if not bool(torch.isfinite(loss)):
            raise ValueError("trajectory loss exceeds finite range")
        if not loss.requires_grad:
            raise ValueError("loss has no gradient")
        return loss
    finally:
        for module, training in flags:
            module.training = training
