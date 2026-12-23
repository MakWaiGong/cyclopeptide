"""Fixed chemical encodings and explicit *training* corruption pairs.

These helpers connect observed, chemically bound records to the existing chiral
loss. They do not establish independent CIP review, scientific adequacy, split
independence, or blind-inference performance. The repair source explicitly uses
a caller-selected proper subset of the training endpoint; the global source
never uses endpoint geometry. Receptor-context provenance remains the caller's
responsibility. Unsupported symbols fail rather than becoming an UNK token.

Construct one model in the host process, bind it once, and create a lightweight
adapter per chemical graph. ``iter_chemical_complexes`` holds no model, performs
no tensor encoding and does not materialize its input. Pair construction belongs
in the host, not a DataLoader worker. No helper seeds any global RNG or creates
an optimizer/model. The existing trainer may still materialize encoded splits.
"""
from __future__ import annotations

import hashlib
import json
import math
import random

from ..chemistry.coordinates import BoundCoordinates
from ..flow.chiral_pair_encoding import build_paired_chiral_sample
from ..flow.core import _time
from ..flow.torch_chiral_adapter import TorchChiralVelocityAdapter
from ..flow.torch_chiral_velocity import TorchChiralAtomVelocity
from .chemical_bridge import ChemicalComplex, REFERENCE_CODES, build_chemical_complex
from .records import ELEMENT_NAMES


# Static, declared support only: never fit a vocabulary to the current structure,
# loaded CCD subset, train split, validation split, or test data. Ordering is
# frozen lexicographically; any future support revision requires a new version.
ENCODING_VERSION = 'chemical-fixed-v1'
_ATOMS = tuple(sorted(name for name in ELEMENT_NAMES if name != 'UNK'))
_RESIDUES = tuple(sorted(REFERENCE_CODES))
_BONDS = ('single', 'aromatic', 'double', 'triple')
_BOND_CATEGORIES = ((1, 'single'), (1.5, 'aromatic'), (2, 'double'), (3, 'triple'))


def fixed_vocabularies():
    """Return fresh fixed mappings, independent of data and prior callers."""
    return {
        'atoms': dict(zip(_ATOMS, range(len(_ATOMS)))),
        'bonds': dict(zip(_BONDS, range(len(_BONDS)))),
        'target_elements': dict(zip(_ATOMS, range(len(_ATOMS)))),
        'target_residues': dict(zip(_RESIDUES, range(len(_RESIDUES)))),
    }


def fixed_bond_categories():
    """Return a fresh numeric-order mapping; no bond orders are inferred."""
    return dict(_BOND_CATEGORIES)


def fixed_model_dimensions():
    """Constructor dimensions only; the caller chooses all model settings."""
    return dict(num_atom_types=len(_ATOMS), num_bond_types=len(_BONDS),
                num_target_elements=len(_ATOMS), num_target_residues=len(_RESIDUES))


def bind_chemical_model(model):
    """Bind the fixed support to an existing model without touching its RNG.

    Rebinding an identical declaration is allowed by the model. An incompatible
    prior binding or insufficient embedding capacity raises; weights, training
    mode, device and dtype are left unchanged.
    """
    if type(model) is not TorchChiralAtomVelocity:
        raise ValueError('model must be a TorchChiralAtomVelocity')
    model.bind_vocabularies(**fixed_vocabularies())
    model.bind_bond_categories(fixed_bond_categories())
    return model


def _check_chemical(chemical):
    if type(chemical) is not ChemicalComplex:
        raise ValueError('chemical must be a ChemicalComplex')
    if not isinstance(chemical.endpoint, BoundCoordinates):
        raise ValueError('chemical endpoint must be BoundCoordinates, not raw rows')
    if chemical.endpoint.graph != chemical.graph:
        raise ValueError('bound endpoint graph differs from chemical graph')
    if len(chemical.endpoint.coordinates) != len(chemical.graph.atoms):
        raise ValueError('bound endpoint must contain one coordinate per graph atom')
    vocab = fixed_vocabularies()
    # Validate even unselected receptor rows: unsupported input is never silently
    # collapsed into UNK or ignored merely because an interface excluded it.
    for values, key in (([atom.element for atom in chemical.graph.atoms], 'atoms'),
                        (chemical.target.elements, 'target_elements'),
                        (chemical.target.residue_types, 'target_residues')):
        for value in values:
            if value not in vocab[key]:
                raise ValueError(f'unknown {key} vocabulary entry: {value!r}')
    categories = fixed_bond_categories()
    for bond in chemical.graph.bonds:
        if type(bond.order) not in (int, float) or bond.order not in categories:
            raise ValueError(f'unsupported bond order: {bond.order!r}')


def create_chemical_adapter(model, chemical, *, sink):
    """Bind fixed vocabularies and a graph to an explicitly supplied sink.

    The required center set is the chemical bridge's declared set, not an
    independent determination that it is chemically complete or CIP-reviewed.
    Binding/encoding does not evaluate the model or append sink diagnostics.
    """
    _check_chemical(chemical)
    bind_chemical_model(model)
    return TorchChiralVelocityAdapter(
        model, graph=chemical.graph, stereo=chemical.stereo,
        coordinate_unit=chemical.coordinate_unit,
        coordinate_frame=chemical.coordinate_frame,
        **fixed_vocabularies(), bond_categories=fixed_bond_categories(),
        required_center_indices=tuple(row.center for row in chemical.stereo.centers),
        sink=sink)


def _pair_rng(seed, source_id, parent_id, branch):
    # Stable domain-separated sample seed, independent of iteration order and
    # Python's randomized hash(). SHA-256 here is only a deterministic seed mixer.
    payload = json.dumps([ENCODING_VERSION, seed, source_id, parent_id, branch],
                         ensure_ascii=True, separators=(',', ':')).encode('ascii')
    return random.Random(int.from_bytes(hashlib.sha256(payload).digest(), 'big'))


def build_chemical_pair(adapter, chemical, *, seed, source_id, parent_id,
                        retained_indices, t_global, t_repair, noise_scale,
                        training_endpoint_corruption):
    """Encode one real-bound, explicitly identified training corruption pair.

    ``seed`` is an integer in [0, 2**63). Branch RNGs are private and depend on
    seed/source_id/parent_id, not access order. Both noise starts use only the
    mean of selected receptor target rows plus isotropic Gaussian noise with
    positive ``noise_scale`` (in the declared coordinate unit). Global noise
    uses no clean peptide position, center, extent or contact information.

    ``retained_indices`` must be an explicit tuple/list of unique graph indices,
    nonempty and not the full graph. Exactly those repair rows are copied from
    the bound training endpoint; all other repair rows remain receptor-centered
    noise. Therefore ``training_endpoint_corruption`` must explicitly be True.
    This path is NOT a blind-inference repair initializer. Times and identities
    have no defaults. The caller owns source uniqueness and parent/split truth.

    The existing encoder checks both exact-key conditions and actual graph /
    stereo / target declarations. No raw-endpoint-order assertion is accepted.
    A BoundCoordinates record checks declared atom correspondence, not original
    source authenticity. All returned tensors are no-grad leaves. No forward,
    optimization, diagnostic-sink write or global RNG operation takes place.
    """
    _check_chemical(chemical)
    if type(adapter) is not TorchChiralVelocityAdapter:
        raise ValueError('adapter must be a TorchChiralVelocityAdapter')
    if type(seed) is not int or not 0 <= seed < 2**63:
        raise ValueError('seed must be an integer in [0, 2**63)')
    for value, name in ((source_id, 'source_id'), (parent_id, 'parent_id')):
        if type(value) is not str or not value.strip():
            raise ValueError(f'{name} must be a nonblank string')
    if training_endpoint_corruption is not True:
        raise ValueError('training_endpoint_corruption must explicitly be True; not blind inference')
    if (type(noise_scale) not in (int, float) or not math.isfinite(noise_scale)
            or noise_scale <= 0):
        raise ValueError('noise_scale must be positive and finite')
    n = len(chemical.graph.atoms)
    if (type(retained_indices) not in (tuple, list) or
            not 0 < len(retained_indices) < n or
            any(type(i) is not int or not 0 <= i < n for i in retained_indices) or
            len(set(retained_indices)) != len(retained_indices)):
        raise ValueError('retained_indices must be explicit unique indices forming a nonempty proper subset')
    t_global, t_repair = _time(t_global), _time(t_repair)
    rows = [row for row, selected in zip(chemical.target.coordinates,
                                        chemical.target.interface_mask) if selected]
    center = tuple(math.fsum(row[axis] / len(rows) for row in rows) for axis in range(3))

    def noise(branch):
        rng = _pair_rng(seed, source_id, parent_id, branch)
        return tuple(tuple(center[axis] + rng.gauss(0.0, noise_scale)
                           for axis in range(3)) for _ in range(n))

    start_global = noise('glob')
    repair = list(noise('repair'))
    retained = {i: chemical.endpoint.coordinates[i] for i in retained_indices}
    for i, position in retained.items():
        repair[i] = position
    return build_paired_chiral_sample(
        adapter, source_id=source_id, parent_id=parent_id,
        condition_global=chemical.flow_condition('glob', retained_positions={}),
        condition_repair=chemical.flow_condition('repair', retained_positions=retained),
        start_global=start_global, start_repair=tuple(repair), endpoint=chemical.endpoint,
        t_global=t_global, t_repair=t_repair)


def iter_chemical_complexes(samples, library, *, policy):
    """Lazily convert ParsedComplex inputs; propagate the first bridge failure.

    No list, model, adapter, random state or tensor batch is held here. Pair
    encoding must be performed separately in the host process. Caller-provided
    iterables remain responsible for worker sharding and source verification;
    this does not authorize a split or replace exhaustion-level archive checks.
    """
    for sample in samples:
        yield build_chemical_complex(sample, library, policy=policy)
