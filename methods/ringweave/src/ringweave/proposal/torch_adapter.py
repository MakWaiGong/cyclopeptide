"""Explicit inference bridge from a torch scorer to graph proposal callbacks.

This is not a complete generator or a chemical validator. The caller supplies
the feature encoder, action enumeration, legality, transitions and complete
graph validation. The encoder must use the model's training-time vocabulary and
feature semantics and a permitted target-only condition. No provenance or
training quality is established here. Do not share a model concurrently while
the adapter temporarily changes its training flags.
"""

import torch

from .torch_proposal import TorchGraphProposal


class TorchGraphLogits:
    """Callable ``ProposalCallbacks.logits`` using a trained graph scorer.

    ``features(graph, protein, region)`` returns ``(type_ids, node_features,
    condition)`` in exactly the model's dtype, device, order and vocabulary.
    The sampler passes only its legal, ordered ``Action`` objects. We score
    exactly these actions, return Python floats in the same order, and never
    perform sampling here. The sampler and its explicit RNG own sampling.

    Each call rejects any current module whose bound ``train`` method differs
    from ``torch.nn.Module.train`` before changing flags or calling features.
    Evaluation uses no autograd and restores pre-existing per-module training
    flags, including on an exception. The model must not be used or modified
    concurrently. This is not a guarantee about arbitrary custom module
    behavior: features, model forward and forward hooks can have side effects
    (including changes to parameters, RNGs, gradients or other state) that the
    adapter does not undo.
    """

    def __init__(self, model, features):
        if not isinstance(model, TorchGraphProposal):
            raise ValueError("model must be a TorchGraphProposal")
        if not callable(features):
            raise ValueError("features must be callable")
        self.model = model
        self.features = features

    def __call__(self, graph, legal_actions, protein, region):
        if not isinstance(legal_actions, (tuple, list)) or not legal_actions:
            raise ValueError("legal_actions must be a nonempty tuple or list")
        modules = tuple(self.model.modules())
        if any(getattr(module.train, "__func__", None) is not torch.nn.Module.train
               or getattr(module.train, "__self__", None) is not module
               for module in modules):
            raise ValueError("model modules must not override train()")
        flags = [(module, module.training) for module in modules]
        try:
            # Do not dispatch an overridden model.eval(); the base train method
            # has the same evaluation-mode effect for the checked module tree.
            torch.nn.Module.train(self.model, False)
            with torch.no_grad():
                type_ids, node_features, condition = self.features(graph, protein, region)
                device = self.model.type_embedding.weight.device
                mask = torch.ones(len(legal_actions), dtype=torch.bool, device=device)
                logits = self.model(graph, type_ids, node_features, condition,
                                    legal_actions, mask)
                return tuple(float(value) for value in logits.detach().cpu().tolist())
        finally:
            for module, training in flags:
                module.training = training
