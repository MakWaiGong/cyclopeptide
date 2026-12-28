"""In-memory fixed-frame records for an already authenticated inventory.

The caller must independently authenticate and bind the case, method, ordered
occurrences, actual coordinates and source, unit, numbered graph, shared frame,
and stereochemical validity of *every* label-preserving automorphism. Names,
digests and True flags do not establish those facts or blind-evaluation status.
Only trusted ordinary Python objects are supported; the caller must prevent
concurrent mutation while all inputs are sampled. This is not a sandbox or a
cross-source atomic snapshot. Empty/missing axes are rejected: the upstream
ledger producer must handle them according to its own protocol.

No header, manifest, hash, execution, selection, or review record is produced.
Any validation or computation error propagates; no partial records are returned.
"""
from ringweave.evolution.conformer_dedup import Conformer, LabelledGraph
from analysis.bridges import fixed_frame_matrix as _fixed
from evaluation.src.validators.protocol import token


def _ids(values, name, limit):
    if type(values) not in (list, tuple) or not 1 <= len(values) <= limit:
        raise ValueError(f'{name} must be a nonempty list or tuple within its limit')
    result = tuple(values)
    if not all(token(value) for value in result) or len(set(result)) != len(result):
        raise ValueError(f'{name} must contain unique valid tokens')
    return result


def _owned_axis(axis, name, limit, max_nodes):
    # Reuse the primitive's exact input validation and reconstruct each graph
    # with fresh built-in tuples, so output processing reads no caller container.
    captured = _fixed._snapshot_axis(axis, name, limit, max_nodes)
    result = []
    for conformer in captured:
        graph = conformer.graph
        owned_graph = LabelledGraph(tuple(label for label in graph.labels),
                                    tuple(tuple(part for part in edge) for edge in graph.edges),
                                    graph.stereo_automorphisms_certified)
        result.append(Conformer(conformer.graph_key, conformer.conformation_key,
                                owned_graph, conformer.coordinates,
                                old=conformer.old, locked=conformer.locked))
    return tuple(result)


def fixed_frame_records(case, method, reference_ids, observation_ids, references, observations, *,
                        max_references, max_observations, max_cells, max_nodes,
                        max_attempts, max_pair_atom_permutations):
    """Return (matrix_record, pair_rows) for one fully successful measurement.

    IDs are caller-authenticated ordered lists/tuples, not verified source pins.
    Axis IDs must equal the sampled conformer IDs position by position. Empty axes
    are rejected rather than scored; failures propagate without any result.
    Each pair's number is taken directly from the one computed matrix.
    """
    if not token(case) or not token(method):
        raise ValueError('case and method must be valid tokens')
    _fixed._limit(max_references, 'max_references', _fixed._MAX_AXIS)
    _fixed._limit(max_observations, 'max_observations', _fixed._MAX_AXIS)
    _fixed._limit(max_cells, 'max_cells', _fixed._MAX_CELLS)
    _fixed._limit(max_nodes, 'max_nodes', 32)
    _fixed._limit(max_attempts, 'max_attempts', 1_000_000)
    _fixed._limit(max_pair_atom_permutations, 'max_pair_atom_permutations', _fixed._MAX_WORK)
    rows = _ids(reference_ids, 'reference_ids', max_references)
    columns = _ids(observation_ids, 'observation_ids', max_observations)
    for axis, ids, name, limit in ((references, rows, 'references', max_references),
                                    (observations, columns, 'observations', max_observations)):
        if type(axis) not in (list, tuple):
            raise ValueError(f'{name} must be a list or tuple')
        if not 1 <= len(axis) <= limit or len(axis) != len(ids):
            raise ValueError(f'{name} length must match its ID axis within its limit')
    if len(rows) * len(columns) > max_cells:
        raise ValueError('matrix cell budget exceeded')
    refs = _owned_axis(references, 'references', max_references, max_nodes)
    obs = _owned_axis(observations, 'observations', max_observations, max_nodes)
    if tuple(item.conformation_key for item in refs) != rows:
        raise ValueError('reference IDs differ from conformer order')
    if tuple(item.conformation_key for item in obs) != columns:
        raise ValueError('observation IDs differ from conformer order')
    first = refs[0]
    if any(item.graph_key != first.graph_key or item.graph != first.graph for item in refs + obs):
        raise ValueError('all conformers must have the same graph key and numbered graph')
    distances = _fixed.fixed_frame_matrix(
        refs, obs, max_references=max_references, max_observations=max_observations,
        max_cells=max_cells, max_nodes=max_nodes, max_attempts=max_attempts,
        max_pair_atom_permutations=max_pair_atom_permutations)
    matrix = dict(case=case, method=method, rows=list(rows), columns=list(columns), distances=distances)
    pairs = [dict(case=case, method=method, reference=ref,
                  cells=[[column, 'ok', value] for column, value in zip(columns, values, strict=True)])
             for ref, values in zip(rows, distances, strict=True)]
    return matrix, pairs