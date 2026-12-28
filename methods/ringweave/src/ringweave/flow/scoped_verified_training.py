"""Opt-in verified-byte train/validation reconstruction diagnostics.

Manifest and byte declarations are caller-trusted claims, not proof of origin,
split correctness, permission or object semantics. Only trusted callbacks are
allowed: they can access arbitrary paths, allocate resources, and have external,
irreversible (including concurrent) side effects. This is not an OS sandbox;
request logs cannot prove a callback did not independently inspect test data.
All selected bytes are checked before parsing; max_total bounds bytes, not pair
counts, parser work or GPU resources. Validation and repair use endpoint truth,
so they are reconstruction diagnostics, not blind evaluation.

Do not concurrently mutate other model configuration during a call. Pause and
resume inherit the underlying trainer's limitations, exceptions and potential
checkpoint publication effects. No samples are returned separately.
"""
from .split_scoped_loading import ManifestEntry
from .scoped_verified_bytes import ByteDeclaration, load_verified_bytes
from .scoped_training import train_scoped_torch_velocity


def train_verified_scoped_torch_velocity(
        manifest, declarations, *, max_sources, max_one, max_total,
        fetch_bytes, parse_bytes, pair_seed, element_types, bond_types, alpha,
        epochs, learning_rate, seed, replicas=1, global_sigma=1.0,
        retained_sigma=0.1, fragment_sigma=1.0, patience=None, hidden=32,
        model=None, pause_at=None, checkpoint_path=None, resume_sha256=None,
        source_identity=None):
    """Snapshot declarations, then reuse scoped preflight, loading and trainer.

    Exact tuples, bounded counts and exact record/field types are required to
    reconstruct independent metadata before any callbacks. Semantic checks of
    the complete declarations and limits occur before the first external byte
    fetch; pair options and full manifest are preflighted by the scoped loader.
    Alpha/rate and vocabularies require exact builtins, enabling the existing
    early trainer checks; other scalar options are similarly restricted where
    needed to avoid custom conversion methods. Vocabulary key/value exact-type
    checks run before the existing preflight and may change error precedence.
    The trainer receives independent dictionary copies, equal in contents but
    not identical to the caller's dictionaries. Do not mutate inputs concurrently
    during snapshotting. Callbacks and environment remain trusted, not sandboxed.
    Model and checkpoint path are passed unchanged, not snapshotted; model may be
    rejected by the trainer after reading. Record/model/vocabulary coverage and
    checkpoint content may also fail after reading. Exceptions propagate without
    partial return; earlier external effects remain.
    """
    if type(max_sources) is not int or max_sources <= 0:
        raise ValueError('max_sources must be a positive exact integer')
    if type(manifest) is not tuple or type(declarations) is not tuple:
        raise ValueError('manifest and declarations must be exact tuples')
    if len(manifest) > max_sources or len(declarations) > max_sources:
        raise ValueError('manifest or declarations exceed max_sources')
    if len(declarations) != len(manifest):
        raise ValueError('declaration count must match the manifest')
    snapshots = []
    for entry in manifest:
        if (type(entry) is not ManifestEntry or
                any(type(v) is not str for v in
                    (entry.source_id, entry.parent_id, entry.split))):
            raise ValueError('manifest entries must have exact string fields')
        snapshots.append(ManifestEntry(entry.source_id, entry.parent_id, entry.split))
    manifest = tuple(snapshots)
    snapshots = []
    for item in declarations:
        if (type(item) is not ByteDeclaration or type(item.source_id) is not str or
                type(item.byte_length) is not int or type(item.sha256) is not str):
            raise ValueError('declarations must have exact field types')
        snapshots.append(ByteDeclaration(item.source_id, item.byte_length, item.sha256))
    declarations = tuple(snapshots)
    if type(alpha) not in (int, float) or type(learning_rate) not in (int, float):
        raise ValueError('alpha and learning_rate must be exact numbers')
    if type(element_types) is not dict or type(bond_types) is not dict:
        raise ValueError('vocabularies must be exact dictionaries')
    # Do not copy until all key/value types have been checked. In particular,
    # never hash, compare, convert or deepcopy a caller-defined key here.
    if any(type(k) is not str or type(v) is not int
           for k, v in element_types.items()):
        raise ValueError('element vocabulary requires exact string keys and integer values')
    if any(type(k) not in (int, float) or type(v) is not int
           for k, v in bond_types.items()):
        raise ValueError('bond vocabulary requires exact numeric keys and integer values')
    element_types = element_types.copy()
    bond_types = bond_types.copy()
    if type(pair_seed) is not int or type(replicas) is not int:
        raise ValueError('pair_seed and replicas must be exact integers')
    if any(type(v) not in (int, float) for v in
           (global_sigma, retained_sigma, fragment_sigma)):
        raise ValueError('noise scales must be exact numbers')

    verified = None
    def fetcher(source_id):
        nonlocal verified
        if verified is None:
            records = load_verified_bytes(
                manifest, declarations, authorized_splits=('train', 'val'),
                max_sources=max_sources, max_one=max_one, max_total=max_total,
                fetch_bytes=fetch_bytes, parse_bytes=parse_bytes)
            verified = {record.metadata.source_id: record for record in records}
        return verified[source_id].structure

    return train_scoped_torch_velocity(
        manifest, fetcher=fetcher, pair_seed=pair_seed,
        element_types=element_types, bond_types=bond_types, alpha=alpha,
        epochs=epochs, learning_rate=learning_rate, seed=seed, replicas=replicas,
        global_sigma=global_sigma, retained_sigma=retained_sigma,
        fragment_sigma=fragment_sigma, patience=patience, hidden=hidden,
        model=model, pause_at=pause_at, checkpoint_path=checkpoint_path,
        resume_sha256=resume_sha256, source_identity=source_identity)
