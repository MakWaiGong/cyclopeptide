"""Inference bridge from an assembly action scorer to proposal callbacks.

This adapter does not enumerate actions, validate chemistry, sample, or apply a
softmax. Feature provenance, vocabulary and the absence of leakage remain the
caller's responsibility; neither this adapter nor policy acceptance certifies
chemical validity. The scorer output is real model output, not a placeholder.
"""

import torch

from .torch_assembly_scorer import TorchAssemblyActionScorer


class TorchAssemblyLogits:
    """Callable ``AssemblyProposalCallbacks.logits`` for an assembly scorer.

    ``features(state, protein, region)`` is a trusted callable returning
    ``(type_ids, node_features, condition)`` in the model's required vocabulary,
    order, dtype and device. The original complete state and the original ordered
    legal action sequence are passed to the model unchanged. The sampler has
    already filtered legality, so the mask is all True. Empty actions are an
    error when this callable is invoked directly.

    Each call checks all current modules for an overridden or replaced ``train``
    before temporarily switching the module tree to evaluation mode. Features
    and scoring run under ``torch.no_grad()``; each original training flag is
    restored even on error. Do not use or modify the model concurrently: these
    flags are temporarily changed. Arbitrary hooks, callbacks, RNG, parameter or
    other side effects are not restored. Neither feature provenance nor absence
    of information leakage is authenticated.
    """

    def __init__(self, model, features):
        if type(model) is not TorchAssemblyActionScorer:
            raise ValueError("model must be an exact TorchAssemblyActionScorer")
        if not callable(features):
            raise ValueError("features must be callable")
        self.model = model
        self.features = features

    def __call__(self, state, legal_actions, protein, region):
        model, features = self.model, self.features
        if type(model) is not TorchAssemblyActionScorer:
            raise ValueError("model must be an exact TorchAssemblyActionScorer")
        if not callable(features):
            raise ValueError("features must be callable")
        if not isinstance(legal_actions, (tuple, list)) or not legal_actions:
            raise ValueError("legal_actions must be a nonempty tuple or list")
        modules = tuple(model.modules())
        if any(getattr(module.train, "__func__", None) is not torch.nn.Module.train
               or getattr(module.train, "__self__", None) is not module
               for module in modules):
            raise ValueError("model modules must not override or replace train()")
        flags = [(module, module.training) for module in modules]
        try:
            torch.nn.Module.train(model, False)
            with torch.no_grad():
                type_ids, node_features, condition = features(state, protein, region)
                device = model.encoder.type_embedding.weight.device
                mask = torch.ones(len(legal_actions), dtype=torch.bool, device=device)
                logits = model(state, type_ids, node_features, condition,
                               legal_actions, mask)
                if (not isinstance(logits, torch.Tensor) or
                        not torch.is_floating_point(logits) or
                        logits.shape != (len(legal_actions),) or
                        not bool(torch.isfinite(logits).all())):
                    raise ValueError("model logits must be a finite floating Tensor of shape [A]")
                return tuple(float(value) for value in logits.detach().cpu().tolist())
        finally:
            for module, training in flags:
                module.training = training
