"""Observed PDB records to explicit joint-flow labels, not chemical admission.

Only caller-declared interfaces and residue order are accepted. No archive is
opened, no random coordinates are generated and no training is started here.
The record contains sparse *observed* endpoint coordinates; a trainer must fill
ghost and initial coordinates independently. Endpoint labels are not a model
condition. JSON round trips check values, not provenance or chemical truth.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass, fields
import json
import math
import re

from ..chemistry.expansion import Atom, AtomGraph, Bond
from .chemical_bridge import POLYMER_RULE, _residue_id
from .joint_catalog import JointCatalog
from .records import (
    AtomRecord, CovalentConnection, DataValidationError, ParsedChain,
    ParsedComplex, ResidueIdentity,
)


RECORD_SCHEMA = 'joint-training-record-v1'
ENCODER_VERSION = 'observed-joint-heavy-v1'
MAX_JSON_BYTES = 8 * 1024 * 1024
_HYDROGEN = frozenset(('H', 'D', 'T'))
_RECORD_FIELDS = (
    'source_id', 'parent_id', 'layout_fingerprint', 'tokens', 'slot_indices',
    'coordinates', 'target_coordinates', 'target_elements', 'target_residues',
    'interface_mask', 'provenance',
)


def _text(value, name):
    if type(value) is not str or not value.strip():
        raise DataValidationError(f'{name} must be a nonblank string')


def _digest(value, name, length=64, allow_empty=False):
    if allow_empty and value == '':
        return
    if type(value) is not str or re.fullmatch('[0-9a-f]{' + str(length) + '}', value) is None:
        raise DataValidationError(f'{name} must be a lowercase {length}-digit digest')


def _xyz(value, name):
    if (type(value) is not tuple or len(value) != 3 or
            any(type(v) not in (int, float) for v in value)):
        raise DataValidationError(f'{name} must be a finite numeric xyz tuple')
    try:
        result = tuple(float(v) for v in value)
    except OverflowError as error:
        raise DataValidationError(f'{name} is outside finite coordinate range') from error
    if not all(math.isfinite(v) for v in result):
        raise DataValidationError(f'{name} must be finite')
    return result


def _json_values(value):
    """Bound recursive metadata validation; this is not source authentication."""
    remaining = 200000

    def visit(item, depth):
        nonlocal remaining
        remaining -= 1
        if remaining < 0 or depth > 32:
            raise DataValidationError('JSON metadata exceeds the node/depth limit')
        if type(item) is dict:
            if any(type(key) is not str for key in item):
                raise DataValidationError('JSON object keys must be strings')
            for child in item.values():
                visit(child, depth + 1)
        elif type(item) is list:
            for child in item:
                visit(child, depth + 1)
        elif type(item) is float:
            if not math.isfinite(item):
                raise DataValidationError('JSON numbers must be finite')
        elif type(item) not in (str, int, bool, type(None)):
            raise DataValidationError('metadata must contain only plain JSON values')

    visit(value, 0)


def validate_target_encoding(value):
    """Validate a complete declared target vocabulary without importing torch.

    Success returns None. Labels are nonblank strings and IDs must be unique,
    contiguous exact integers from zero. This verifies the declaration's shape,
    not its chemical semantics or agreement with another encoder/model; consumers
    must compare the complete mappings against their own frozen binding.
    """
    if (type(value) is not dict or
            set(value) != {'target_elements', 'target_residues', 'coordinate_unit'} or
            type(value['coordinate_unit']) is not str or value['coordinate_unit'] != 'angstrom'):
        raise DataValidationError('target_encoding requires two complete mappings and angstrom coordinate_unit')
    for name in ('target_elements', 'target_residues'):
        mapping = value[name]
        if (type(mapping) is not dict or not mapping or
                any(type(label) is not str or not label.strip() for label in mapping) or
                any(type(index) is not int for index in mapping.values()) or
                set(mapping.values()) != set(range(len(mapping)))):
            raise DataValidationError(f'target_encoding {name} must have nonblank labels and unique contiguous integer IDs')


@dataclass(frozen=True)
class JointTrainingRecord:
    """One endpoint label and its observed coordinates in canonical slot order.

    ``provenance`` is defensively copied, but its nested dictionaries/lists remain
    mutable. Consumers must snapshot records and must not mutate them concurrently.
    ``coordinate_unit='angstrom'``, nonblank ``coordinate_frame`` and a train/val
    ``source_split`` are required provenance declarations. The unit and frame
    jointly cover ligand and target rows; no conversion or registration is inferred.
    ``target_encoding`` must declare complete target element/residue mappings
    and the same angstrom unit. Training must compare them with its model binding.
    Construction validates structure and these declarations, not scientific truth.
    Consumers must also validate against their actual catalog before training.
    """

    source_id: str
    parent_id: str
    layout_fingerprint: str
    tokens: tuple[int, ...]
    slot_indices: tuple[int, ...]
    coordinates: tuple[tuple[float, float, float], ...]
    target_coordinates: tuple[tuple[float, float, float], ...]
    target_elements: tuple[int, ...]
    target_residues: tuple[int, ...]
    interface_mask: tuple[bool, ...]
    provenance: dict

    def __post_init__(self):
        # Reject mutable row collections rather than silently taking an ambiguous
        # snapshot from an iterator. JSON loading performs its explicit conversion.
        for name in ('coordinates', 'target_coordinates'):
            value = getattr(self, name)
            if type(value) is not tuple:
                raise DataValidationError(f'{name} must be a tuple')
            object.__setattr__(self, name, tuple(_xyz(row, name) for row in value))
        if type(self.provenance) is not dict:
            raise DataValidationError('provenance must be a plain dict')
        _json_values(self.provenance)
        object.__setattr__(self, 'provenance', deepcopy(self.provenance))
        validate_joint_training_record(self)


def validate_joint_training_record(record, *, catalog=None):
    """Return None on valid values; a catalog additionally checks endpoint geometry.

    The supplied catalog binds tokens, canonical atom rows and every active
    tetrahedron to independent reference directions, rejecting mirrored or
    degenerate observations. Unit/frame declarations cover ligand and target
    together and are mandatory even without a catalog. This detects internal
    contradictions, not authentic source/split labels, actual frame alignment or
    independently reviewed chemistry. In particular JSON is not admitted data.
    No model, tensor encoding, archive access or random operation is performed.
    """
    if type(record) is not JointTrainingRecord:
        raise DataValidationError('record must be an exact JointTrainingRecord')
    _text(record.source_id, 'source_id')
    _text(record.parent_id, 'parent_id')
    _digest(record.layout_fingerprint, 'layout_fingerprint')
    for name in ('tokens', 'slot_indices', 'target_elements', 'target_residues'):
        value = getattr(record, name)
        if (type(value) is not tuple or not value or
                any(type(i) is not int or i < 0 for i in value)):
            raise DataValidationError(f'{name} must be a nonempty nonnegative integer tuple')
    if len(record.tokens) < 2:
        raise DataValidationError('tokens must contain residue and closure labels')
    if len(set(record.slot_indices)) != len(record.slot_indices):
        raise DataValidationError('slot_indices must be unique')
    for name in ('coordinates', 'target_coordinates'):
        value = getattr(record, name)
        if type(value) is not tuple or not value:
            raise DataValidationError(f'{name} must be a nonempty tuple')
        for row in value:
            _xyz(row, name)
    if len(record.coordinates) != len(record.slot_indices):
        raise DataValidationError('coordinates must match slot_indices')
    m = len(record.target_coordinates)
    if (len(record.target_elements) != m or len(record.target_residues) != m or
            type(record.interface_mask) is not tuple or len(record.interface_mask) != m or
            any(type(v) is not bool for v in record.interface_mask) or
            not any(record.interface_mask)):
        raise DataValidationError('target fields must align and interface_mask must select atoms')
    if type(record.provenance) is not dict:
        raise DataValidationError('provenance must be a plain dict')
    _json_values(record.provenance)
    if record.provenance.get('coordinate_unit') != 'angstrom':
        raise DataValidationError("provenance requires coordinate_unit='angstrom' for ligand and target")
    _text(record.provenance.get('coordinate_frame'), 'provenance coordinate_frame for ligand and target')
    source_split = record.provenance.get('source_split')
    if type(source_split) is not str or source_split not in ('train', 'val'):
        raise DataValidationError('provenance source_split must explicitly be train or val')
    target_encoding = record.provenance.get('target_encoding')
    validate_target_encoding(target_encoding)
    for name in ('target_elements', 'target_residues'):
        if any(index >= len(target_encoding[name]) for index in getattr(record, name)):
            raise DataValidationError(f'{name} contain an index outside the declared target_encoding')
    for key in ('pdb_sha256', 'catalog_sha256', 'reference_manifest_sha256'):
        if key in record.provenance:
            _digest(record.provenance[key], key)
    if 'reference_hashes' in record.provenance:
        hashes = record.provenance['reference_hashes']
        if type(hashes) is not dict:
            raise DataValidationError('reference_hashes must be a dict')
        for code, digest in hashes.items():
            _text(code, 'reference code')
            _digest(digest, 'reference hash')
    if 'source_md5' in record.provenance:
        _digest(record.provenance['source_md5'], 'source_md5', 32, allow_empty=True)
    if catalog is not None:
        if type(catalog) is not JointCatalog:
            raise DataValidationError('catalog must be an exact JointCatalog')
        if record.layout_fingerprint != catalog.layout.fingerprint():
            raise DataValidationError('record layout_fingerprint differs from catalog')
        catalog.layout.validate_tokens(record.tokens, allow_mask=False)
        decoded = catalog.decode_endpoint(record.tokens)
        if record.slot_indices != decoded.slot_indices:
            raise DataValidationError('record slots must exactly match canonical decoded atom order')
        unit_order = tuple(dict.fromkeys(atom.unit for atom in decoded.graph.atoms))
        catalog.bind_graph_endpoint(
            decoded.graph, record.coordinates, unit_order=unit_order,
            coordinate_unit=record.provenance['coordinate_unit'],
            coordinate_frame=record.provenance['coordinate_frame'])


def record_to_dict(record):
    """Serialize a validated record as plain JSON-compatible values."""
    validate_joint_training_record(record)
    result = {'schema': RECORD_SCHEMA}
    for field in fields(JointTrainingRecord):
        value = getattr(record, field.name)
        if field.name in ('coordinates', 'target_coordinates'):
            value = [list(row) for row in value]
        elif type(value) is tuple:
            value = list(value)
        else:
            value = deepcopy(value)
        result[field.name] = value
    return result


def record_from_dict(value):
    """Check schema/values/declarations, not source truth or catalog geometry.

    Call ``validate_joint_training_record(record, catalog=actual_catalog)`` before
    training; otherwise atom/stereo correspondence has not been checked here.
    """
    if (type(value) is not dict or set(value) != {'schema', *_RECORD_FIELDS} or
            value['schema'] != RECORD_SCHEMA):
        raise DataValidationError('unsupported or incomplete joint-training-record schema')
    _json_values(value)
    kwargs = {key: value[key] for key in _RECORD_FIELDS}
    for name in ('tokens', 'slot_indices', 'target_elements', 'target_residues', 'interface_mask'):
        if type(kwargs[name]) is not list:
            raise DataValidationError(f'serialized {name} must be a JSON array')
        kwargs[name] = tuple(kwargs[name])
    for name in ('coordinates', 'target_coordinates'):
        rows = kwargs[name]
        if type(rows) is not list or any(type(row) is not list for row in rows):
            raise DataValidationError(f'serialized {name} must be an array of arrays')
        kwargs[name] = tuple(tuple(row) for row in rows)
    return JointTrainingRecord(**kwargs)


def _byte_limit(value):
    if type(value) is not int or value <= 0:
        raise DataValidationError('max_bytes must be a positive integer')


def record_to_json(record, *, max_bytes=MAX_JSON_BYTES):
    _byte_limit(max_bytes)
    result = json.dumps(record_to_dict(record), sort_keys=True, separators=(',', ':'), allow_nan=False)
    if len(result.encode('utf-8')) > max_bytes:
        raise DataValidationError('record JSON exceeds max_bytes')
    return result


def record_from_json(value, *, max_bytes=MAX_JSON_BYTES):
    """Read one bounded JSON string/byte value; never open a path or unpickle."""
    _byte_limit(max_bytes)
    if type(value) not in (str, bytes):
        raise DataValidationError('record JSON must be str or bytes, not a path')
    raw = value.encode('utf-8') if type(value) is str else value
    if len(raw) > max_bytes:
        raise DataValidationError('record JSON exceeds max_bytes')

    def pairs(items):
        result = {}
        for key, item in items:
            if key in result:
                raise DataValidationError(f'duplicate JSON key: {key}')
            result[key] = item
        return result

    def constant(token):
        raise DataValidationError(f'nonfinite JSON constant: {token}')

    try:
        parsed = json.loads(raw.decode('utf-8'), object_pairs_hook=pairs, parse_constant=constant)
    except (UnicodeError, json.JSONDecodeError, RecursionError) as error:
        raise DataValidationError('invalid joint record JSON') from error
    return record_from_dict(parsed)


def _check_chain(chain, name):
    if type(chain) is not ParsedChain:
        raise DataValidationError(f'{name} must be a ParsedChain')
    _text(chain.chain_id, f'{name} chain_id')
    if (type(chain.residues) is not tuple or not chain.residues or
            any(type(residue) is not ResidueIdentity for residue in chain.residues) or
            len(set(chain.residues)) != len(chain.residues)):
        raise DataValidationError(f'{name} residues must be unique and explicit')
    for residue in chain.residues:
        if (type(residue.number) is not int or type(residue.insertion_code) is not str or
                type(residue.record_type) is not str or residue.record_type not in ('ATOM', 'HETATM')):
            raise DataValidationError(f'{name} residue identity has invalid fields')
        _text(residue.chain, 'residue chain')
        _text(residue.name, 'residue name')
    if (type(chain.atoms) is not tuple or not chain.atoms or
            any(type(atom) is not AtomRecord for atom in chain.atoms)):
        raise DataValidationError(f'{name} atoms must be explicit AtomRecord values')
    if (set(atom.residue for atom in chain.atoms) != set(chain.residues) or
            any(residue.chain != chain.chain_id for residue in chain.residues)):
        raise DataValidationError(f'{name} atom/residue/chain membership is inconsistent')
    indices = {residue: i for i, residue in enumerate(chain.residues)}
    if (type(chain.atom_residue_indices) is not tuple or
            any(type(i) is not int for i in chain.atom_residue_indices) or
            chain.atom_residue_indices != tuple(indices[atom.residue] for atom in chain.atoms)):
        raise DataValidationError(f'{name} atom_residue_indices are inconsistent')
    if (type(chain.break_after) is not tuple or
            len(set(chain.break_after)) != len(chain.break_after) or
            any(residue not in indices for residue in chain.break_after)):
        raise DataValidationError(f'{name} TER boundaries are inconsistent')
    seen_names = set()
    for atom in chain.atoms:
        if type(atom.serial) is not int or atom.serial <= 0:
            raise DataValidationError('PDB atom serial must be a positive integer')
        _text(atom.name, 'atom name')
        _text(atom.element, 'atom element')
        if (type(atom.element_inferred) is not bool or type(atom.altloc) is not str or
                (atom.occupancy is not None and (type(atom.occupancy) not in (int, float) or
                                                not math.isfinite(atom.occupancy)))):
            raise DataValidationError('invalid observed atom metadata')
        key = (atom.residue, atom.name)
        if key in seen_names:
            raise DataValidationError('duplicate observed atom name in residue')
        seen_names.add(key)
        _xyz(atom.coordinates, 'observed coordinates')


def encode_joint_complex(sample, catalog, *, source_id, parent_id, unit_order,
                         interface_serials, accept_polymer_backbone):
    """Legacy train/val-only API; heldout observations never become training records."""
    if type(sample) is not ParsedComplex:
        raise DataValidationError('sample must be a ParsedComplex')
    if sample.split not in ('train', 'val'):
        raise DataValidationError('joint training encoder accepts train/val samples only')
    values = bind_joint_observation(sample, catalog, source_id=source_id, parent_id=parent_id,
        unit_order=unit_order, interface_serials=interface_serials,
        accept_polymer_backbone=accept_polymer_backbone)
    record = JointTrainingRecord(**values)
    validate_joint_training_record(record, catalog=catalog)
    return record


def bind_joint_observation(sample, catalog, *, source_id, parent_id, unit_order,
                           interface_serials, accept_polymer_backbone,
                           receptor_chains=None, source_format='pdb', observation_metadata=None):
    """Encode one complete observed HT/SS endpoint under frozen declarations.

    ``unit_order`` covers every ligand residue exactly once, explicitly N-to-C;
    for HT its first entry is the caller's frozen rotational anchor. Polymer
    inference, if explicitly accepted, follows *file* adjacent residue order,
    consecutive integer numbers, blank insertion codes and no TER. A closure
    requires additional explicit connectivity; distances never create bonds.
    Interface serials must be predeclared independently of ligand truth. Their
    source cannot be authenticated here. Only heavy-atom chemistry is represented.
    This shared binder accepts test observations for endpoint AUDIT only and
    returns plain endpoint values, never a training record. The public
    encode_joint_complex wrapper and JointTrainingRecord still require train/val.
    Use a separate target-only parser for heldout generation. This function does
    not authenticate any source/split or authorize training.
    """
    if type(sample) is not ParsedComplex:
        raise DataValidationError('sample must be a ParsedComplex')
    if type(catalog) is not JointCatalog:
        raise DataValidationError('catalog must be an exact JointCatalog')
    _text(source_id, 'source_id')
    _text(parent_id, 'parent_id')
    for name in ('sample_id', 'source', 'split'):
        _text(getattr(sample, name), name)
    if sample.split not in ('train', 'val', 'test'):
        raise DataValidationError('observation split must be train/val/test')
    if source_format not in ('pdb', 'mmcif'):
        raise DataValidationError('unsupported source format')
    if observation_metadata is not None:
        _json_values(observation_metadata)
    if type(sample.archive_member) is not str or type(sample.model) is not int or sample.model < 1:
        raise DataValidationError('invalid archive member or PDB model declaration')
    if type(accept_polymer_backbone) is not bool:
        raise DataValidationError('accept_polymer_backbone must be an explicit bool')
    _check_chain(sample.peptide, 'peptide')
    receptors = (sample.receptor,) if receptor_chains is None else receptor_chains
    if type(receptors) is not tuple or not receptors or receptors[0] != sample.receptor:
        raise DataValidationError('explicit receptor tuple must start with sample.receptor')
    for receptor in receptors:
        _check_chain(receptor, 'receptor')
    chain_ids = [sample.peptide.chain_id] + [r.chain_id for r in receptors]
    if len(set(chain_ids)) != len(chain_ids):
        raise DataValidationError('ligand and receptor chains must be distinct')
    receptor_atoms = tuple(a for r in receptors for a in r.atoms)
    _digest(sample.pdb_sha256, 'pdb_sha256')
    _digest(sample.source_md5, 'source_md5', 32, allow_empty=True)
    if (type(unit_order) is not tuple or any(type(r) is not ResidueIdentity for r in unit_order) or
            len(unit_order) != len(sample.peptide.residues) or
            len(set(unit_order)) != len(unit_order) or set(unit_order) != set(sample.peptide.residues)):
        raise DataValidationError('unit_order must cover each ligand ResidueIdentity exactly once')
    if not catalog.layout.min_residues <= len(unit_order) <= catalog.layout.max_residues:
        raise DataValidationError('observed residue count exceeds explicit catalog length bounds')
    templates = {template.code: template for template in catalog.templates}
    for residue in unit_order:
        if residue.name not in templates:
            raise DataValidationError(f'unsupported ligand template: {residue.name}')
    all_records = sample.peptide.atoms + receptor_atoms
    serials = {atom.serial: atom for atom in all_records}
    if len(serials) != len(all_records):
        raise DataValidationError('PDB atom serials must be unique across selected chains')
    ligand_serials = {atom.serial for atom in sample.peptide.atoms}
    target_serial_set = {atom.serial for atom in receptor_atoms}
    ligand = tuple(atom for atom in sample.peptide.atoms if atom.element.upper() not in _HYDROGEN)
    target = tuple(atom for atom in receptor_atoms if atom.element.upper() not in _HYDROGEN)
    if not ligand or not target:
        raise DataValidationError('ligand and target must each contain observed heavy atoms')
    if (type(interface_serials) is not tuple or not interface_serials or
            any(type(i) is not int for i in interface_serials) or
            len(set(interface_serials)) != len(interface_serials) or
            not set(interface_serials) <= {atom.serial for atom in target}):
        raise DataValidationError('interface_serials must select unique observed receptor heavy atoms')
    from .chiral_loading import fixed_vocabularies

    vocab = fixed_vocabularies()
    try:
        target_elements = tuple(vocab['target_elements'][atom.element.upper()] for atom in target)
        target_residues = tuple(vocab['target_residues'][atom.residue.name] for atom in target)
    except KeyError as error:
        raise DataValidationError(f'unknown target category: {error.args[0]}') from error
    source_rows, atoms = {}, []
    for index, atom in enumerate(ligand):
        references = {ref.name: ref for ref in templates[atom.residue.name].atoms}
        ref = references.get(atom.name)
        if ref is None or ref.element != atom.element.upper():
            raise DataValidationError(f'unknown/mismatched heavy atom {atom.residue.name}.{atom.name}')
        source_rows[(atom.residue, atom.name)] = index
        atoms.append(Atom(index, _residue_id(atom.residue), atom.name, ref.element,
                          ref.formal_charge, ref.stereo, '', atom.residue.name))
    serial_to_row = {atom.serial: i for i, atom in enumerate(ligand)}
    bonds, evidence = {}, []
    polymer_rule = POLYMER_RULE if source_format == 'pdb' else 'mmCIF-entity_poly_seq-consecutive-label-C-N-v1'
    coordinate_frame = ('observed-PDB:sha256:' if source_format == 'pdb' else 'observed-mmcif:sha256:') + sample.pdb_sha256

    def add(first, second, order, source, origin, proof):
        key = tuple(sorted((first, second)))
        if first == second:
            raise DataValidationError('self connection is invalid')
        if key in bonds and (bonds[key].order != order or bonds[key].origin_kind != origin):
            raise DataValidationError('connection conflicts with existing bond order/origin')
        if key not in bonds:
            bonds[key] = Bond(key[0], key[1], float(order), source, origin)
        evidence.append(dict(first=key[0], second=key[1], order=float(order),
                             source=source, origin_kind=origin, proof=proof))

    for residue in sample.peptide.residues:
        template = templates[residue.name]
        for bond in template.bonds:
            first, second = source_rows.get((residue, bond.first)), source_rows.get((residue, bond.second))
            if first is not None and second is not None:
                add(first, second, bond.order, 'joint-catalog-reference', 'template',
                    dict(template=residue.name, sha256=template.source_sha256))
    # This set is defined independently of the caller's rotational HT anchor.
    file_polymer_pairs = set()
    observed_order = tuple(dict.fromkeys(atom.residue for atom in sample.peptide.atoms))
    if observed_order != sample.peptide.residues:
        # A source atom-row permutation is supported when polymer inference is
        # not needed; only actual file adjacency may authorize omitted bonds.
        if accept_polymer_backbone:
            raise DataValidationError('file residue order is inconsistent for polymer inference')
    file_indices = [sample.peptide.residues.index(atom.residue) for atom in sample.peptide.atoms]
    if accept_polymer_backbone and file_indices != sorted(file_indices):
        raise DataValidationError('file atoms are not residue-contiguous for polymer inference')
    for left, right in zip(sample.peptide.residues, sample.peptide.residues[1:]):
        if (left.chain == right.chain and not left.insertion_code and not right.insertion_code and
                type(left.number) is int and type(right.number) is int and
                right.number == left.number + 1 and left not in sample.peptide.break_after):
            first, second = source_rows.get((left, 'C')), source_rows.get((right, 'N'))
            if first is not None and second is not None:
                key = tuple(sorted((first, second)))
                file_polymer_pairs.add(key)
                if accept_polymer_backbone:
                    add(first, second, 1, polymer_rule, 'connection',
                        (dict(file_adjacent=[asdict(left), asdict(right)], no_TER=True) if source_format == 'pdb'
                         else dict(declared_residue_adjacency=[asdict(left), asdict(right)], no_TER=True)))
    if (type(sample.connections) is not tuple or
            any(type(c) is not CovalentConnection for c in sample.connections)):
        raise DataValidationError('connections must be explicit CovalentConnection records')
    explicit_cn, explicit_ss = set(), set()
    for connection in sample.connections:
        first, second = serials.get(connection.first_serial), serials.get(connection.second_serial)
        if (first is None or second is None or connection.first_serial == connection.second_serial or
                connection.source not in (('CONECT', 'LINK', 'SSBOND') if source_format == 'pdb' else ('struct_conn:covale', 'struct_conn:disulf'))):
            raise DataValidationError('unknown, external or invalid explicit connection')
        if (type(connection.first_serial) is not int or type(connection.second_serial) is not int or
                connection.order is not None and
                (type(connection.order) is not int or connection.order not in (1, 2, 3))):
            raise DataValidationError('explicit bond order/serial must have an exact integer type')
        if ((first.serial in ligand_serials and second.serial in target_serial_set) or
                (second.serial in ligand_serials and first.serial in target_serial_set)):
            raise DataValidationError('receptor-ligand covalent connections are unsupported')
        if first.serial not in ligand_serials or second.serial not in ligand_serials:
            continue
        if first.element.upper() in _HYDROGEN or second.element.upper() in _HYDROGEN:
            continue
        i, j = serial_to_row[first.serial], serial_to_row[second.serial]
        key = tuple(sorted((i, j)))
        if first.residue == second.residue:
            existing = bonds.get(key)
            if connection.source in ('SSBOND', 'struct_conn:disulf') or existing is None or existing.origin_kind != 'template':
                raise DataValidationError('explicit intra-residue connection lacks a catalog bond')
            order = existing.order
        else:
            cn = {first.name, second.name} == {'C', 'N'}
            ss = (first.name == second.name == 'SG' and
                  first.residue.name == second.residue.name == 'CYS')
            if not (cn or ss) or connection.source in ('SSBOND', 'struct_conn:disulf') and not ss:
                raise DataValidationError('unsupported explicit crosslink; only peptide C-N and CYS-SG-SG supported')
            order = 1.0
            (explicit_cn if cn else explicit_ss).add(key)
        if connection.order is not None and connection.order != order:
            raise DataValidationError('explicit bond order conflicts with catalog recipe')
        add(i, j, order, 'explicit-' + connection.source,
            'template' if first.residue == second.residue else 'connection',
            (dict(pdb_serials=[first.serial, second.serial], declared_order=connection.order) if source_format == 'pdb'
             else dict(source_atom_rows=[first.serial, second.serial], declared_order=connection.order)))
    graph = AtomGraph(tuple(atoms), tuple(bonds[key] for key in sorted(bonds)))
    order_ids = tuple(_residue_id(residue) for residue in unit_order)
    tokens = catalog.graph_to_tokens(graph, unit_order=order_ids)
    decoded = catalog.decode_endpoint(tokens)
    if decoded.closure[0] == 'HT':
        if not explicit_cn - file_polymer_pairs:
            raise DataValidationError('HT requires explicit closure evidence beyond file-adjacent polymer bonds')
    elif not explicit_ss:
        raise DataValidationError('SS requires an explicit observed SG-SG connection')
    # The catalog owns atom mapping and independent reference-direction checks.
    bound = catalog.bind_graph_endpoint(
        graph, tuple(_xyz(atom.coordinates, 'ligand coordinate') for atom in ligand),
        unit_order=order_ids, coordinate_unit='angstrom',
        coordinate_frame=coordinate_frame)
    by_slot = dict(zip(bound.slot_indices, bound.coordinates))
    if (len(by_slot) != len(ligand) or set(by_slot) != set(decoded.slot_indices)):
        raise DataValidationError('source atoms and decoded slots are not a complete bijection')
    source_slot = dict(zip(bound.slot_indices, range(len(ligand))))
    source_mapping = [dict(source_row=i, slot_index=slot, pdb_serial=atom.serial,
                           atom_name=atom.name, residue=asdict(atom.residue),
                           altloc=atom.altloc, element_inferred=atom.element_inferred)
                      for i, (atom, slot) in enumerate(zip(ligand, bound.slot_indices))]
    provenance = dict(
        schema=ENCODER_VERSION, sample_id=sample.sample_id, source=sample.source,
        source_split=sample.split, archive_member=sample.archive_member, model=sample.model,
        source_md5=sample.source_md5, pdb_sha256=sample.pdb_sha256,
        catalog_sha256=catalog.layout.catalog_sha256,
        reference_hashes={code: templates[code].source_sha256 for code in decoded.residue_codes},
        unit_order=[asdict(residue) for residue in unit_order],
        unit_order_source='caller-declared-frozen-N-to-C-with-external-HT-anchor',
        ht_anchor=asdict(unit_order[0]) if decoded.closure[0] == 'HT' else None,
        closure=list(decoded.closure), accept_polymer_backbone=accept_polymer_backbone,
        polymer_rule=polymer_rule, bond_evidence=evidence,
        explicit_connections=[asdict(connection) for connection in sample.connections],
        ligand_atom_mapping=source_mapping,
        canonical_source_rows=[source_slot[slot] for slot in decoded.slot_indices],
        stripped_hydrogen_serials=[atom.serial for atom in all_records
                                  if atom.element.upper() in _HYDROGEN],
        target_atom_mapping=[dict(row=i, pdb_serial=atom.serial, atom_name=atom.name,
                                  residue=asdict(atom.residue), altloc=atom.altloc)
                             for i, atom in enumerate(target)],
        interface_serials=list(interface_serials),
        interface_policy='caller-declared-serials; no ligand-distance selection; provenance unverified',
        target_encoding=dict(target_elements=dict(vocab['target_elements']),
                             target_residues=dict(vocab['target_residues']),
                             coordinate_unit='angstrom'),
        coordinate_unit='angstrom',
        coordinate_frame=coordinate_frame,
        stereo_policy='catalog-independent-directions; observed geometry checked, not label source',
        status='experimental-observed-joint-record-not-independent-chemical-admission',
    )
    if observation_metadata is not None:
        provenance['source_observation'] = deepcopy(observation_metadata)
    if source_format == 'mmcif':
        provenance['source_sha256'] = provenance.pop('pdb_sha256')
        for mapping in (provenance['ligand_atom_mapping'], provenance['target_atom_mapping']):
            for row in mapping:
                row['source_atom_row'] = row.pop('pdb_serial')
    return dict(source_id=source_id, parent_id=parent_id,
        layout_fingerprint=catalog.layout.fingerprint(), tokens=tokens,
        slot_indices=decoded.slot_indices,
        coordinates=tuple(by_slot[slot] for slot in decoded.slot_indices),
        target_coordinates=tuple(_xyz(atom.coordinates, 'target coordinate') for atom in target),
        target_elements=target_elements, target_residues=target_residues,
        interface_mask=tuple(atom.serial in interface_serials for atom in target), provenance=provenance)


__all__ = ('JointTrainingRecord', 'validate_joint_training_record', 'encode_joint_complex',
           'record_to_dict', 'record_from_dict', 'record_to_json', 'record_from_json',
           'validate_target_encoding', 'bind_joint_observation', 'RECORD_SCHEMA')
