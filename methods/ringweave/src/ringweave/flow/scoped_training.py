"""Explicit opt-in, scoped train/validation reconstruction diagnostic.

The loader requests endpoint truth for BOTH train and val. Repair starts are
constructed from endpoints; training and validation-based selection are
controlled reconstruction diagnostics, not blind testing or a formal model.
Do not present these results as a blind evaluation. The complete frozen
manifest and fetcher must be trusted: declarations do not establish provenance,
licensing, split integrity or absence of leakage. An untrusted fetcher can read
arbitrary data independently; this adapter is not an access-control sandbox,
and cannot undo callback side effects. Concurrent mutation is unsupported.

The returned pairs (including endpoint truth) go unchanged into the existing
trainer as supervised records, never as a separate model feature or audit input.
The trainer may interpolate using the endpoint for its supervised objective.
No test body is requested by the scoped loader; this does not constrain a
fetcher that reads other data on its own. Pause/resume inherits the trainer's
trusted checkpoint/digest requirements and uncertain-publication caveats.
"""

from .scoped_pair_loading import load_scoped_pairs
from .torch_training import (train_torch_velocity, _validate_resume_options,
                             _validate_scalar_options, _validate_vocabulary_indices)
from .torch_adapter import TorchVelocityAdapter


def train_scoped_torch_velocity(
        manifest, *, fetcher, pair_seed, element_types, bond_types, alpha,
        epochs, learning_rate, seed, replicas=1, global_sigma=1.0,
        retained_sigma=0.1, fragment_sigma=1.0, patience=None, hidden=32,
        model=None, pause_at=None, checkpoint_path=None, resume_sha256=None,
        source_identity=None):
    """Load once and train on that exact result; propagate all exceptions.

    ``pair_seed`` controls pair construction; ``seed`` controls trainer RNG.
    Common exact built-in scalar/container options receive the trainer's early
    configuration checks before fetch. Non-dict built-in vocabularies are
    rejected without traversing their contents. Custom numeric or vocabulary
    objects defer all preflight checks to the trainer to avoid extra callbacks;
    in such mixed configurations no invalid option is guaranteed to fail before
    fetch.
    On this preflight path, the adapter's model-independent vocabulary rules
    are also checked before fetch, whereas the direct trainer checks records and
    model first. The derived upper bounds do not check actual model dimensions
    or existing model bindings. When errors coexist, precedence may differ.
    Record-, model-, vocabulary-binding-, and checkpoint-dependent checks
    may still fail after fetch. In the built-in preflight path, enabling
    pause/resume imports its optional dependency before fetch; this checks
    importability only, not checkpoint integrity or future availability.
    Checkpoint options and all trainer hyperparameters retain the underlying
    trainer's semantics. The trusted fetcher must not synchronously mutate the
    caller's vocabularies; this wrapper does not snapshot them, and preflight
    cannot guarantee a later binding succeeds. Fetch/validation failures never
    call the trainer; exceptions propagate without a partial success result.
    """
    # Defer all preflight if a number or vocabulary may invoke caller code;
    # this preserves the trainer's ordering and avoids duplicate callbacks.
    # For exact non-dict built-ins the validator fails its isinstance check
    # without traversing them, even if they contain custom objects. Exact dict
    # validation inspects key types and index types, not custom methods.
    safe = (type(None), bool, int, float, complex, str, bytes, bytearray,
            list, tuple, dict, set, frozenset, range)
    if all(any(type(value) is kind for kind in safe) for value in
           (alpha, learning_rate, element_types, bond_types)):
        opt_in = _validate_resume_options(model=model, pause_at=pause_at,
            checkpoint_path=checkpoint_path, resume_sha256=resume_sha256,
            source_identity=source_identity)
        if opt_in:
            # Match the trainer's dependency/error precedence, without importing
            # this optional module for ordinary (non-checkpoint) calls.
            from ringweave.training.checkpoint import load_checkpoint, save_checkpoint  # noqa: F401
        _validate_scalar_options(alpha=alpha, learning_rate=learning_rate,
            epochs=epochs, pause_at=pause_at, seed=seed, patience=patience, hidden=hidden,
            element_types=element_types, bond_types=bond_types)
        _validate_vocabulary_indices(element_types, bond_types)
        # Prior checks guarantee exact dicts, builtin keys and nonnegative exact
        # int values. Reuse the adapter's rules without constructing a model;
        # derived limits deliberately do not validate any supplied model size.
        for vocab, name in ((element_types, 'element_types'), (bond_types, 'bond_types')):
            TorchVelocityAdapter._vocab(vocab, max(vocab.values()) + 1, name)
    records = load_scoped_pairs(
        manifest, fetcher=fetcher, seed=pair_seed, replicas=replicas,
        global_sigma=global_sigma, retained_sigma=retained_sigma,
        fragment_sigma=fragment_sigma)
    return train_torch_velocity(
        records, element_types=element_types, bond_types=bond_types,
        alpha=alpha, epochs=epochs, learning_rate=learning_rate, seed=seed,
        patience=patience, hidden=hidden, model=model, pause_at=pause_at,
        checkpoint_path=checkpoint_path, resume_sha256=resume_sha256,
        source_identity=source_identity)
