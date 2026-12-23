"""Fail-closed observed-PDB -> heavy-atom chiral-input bridge (not admission).

This experimental bridge freezes explicit CCD bytes and interpretation policies.
It does not establish final protonation, validate a reaction chemically, or admit
data for training. ``verified`` stereo declarations mean ONLY that independently
supplied CCD ideal-coordinate arithmetic and the graph mapping were checked.
They are not independent chemical review. R/S identifies candidate centers but
is NEVER converted to a sign. Endpoint coordinates are checked against reference
signs separately; they never supply labels and are never repaired to fit them.

No distance-based bonding, atom aliases, coordinates, charges or missing heavy
atoms are invented. Only the versioned ASP.CG--LYS.NZ lactam exception can remove
a non-leaving CCD heavy atom, and only with an explicit connection and absent
ASP.OD2. This is an explicit reaction hypothesis, not a chemically admitted state.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
import re
from types import MappingProxyType
from typing import Mapping

from ..chemistry.ccd_cif import parse_ccd_cif
from ..chemistry.ccd_fields import read_cif_field
from ..chemistry.coordinates import AtomCoordinate, BoundCoordinates, bind_atom_coordinates
from ..chemistry.expansion import Atom, AtomGraph, Bond
from ..flow.core import FlowCondition
from ..flow.stereo_condition import StereoCenterDeclaration, StereoCondition
from ..flow.typed_target import TypedTarget
from .records import DataValidationError, ParsedComplex

BRIDGE_VERSION = 'observed-heavy-ccd-bridge-v1'
POLYMER_RULE = 'file-adjacent-blank-icode-consecutive-number-C-N-v1'
EXPLICIT_PEPTIDE_RULE = 'explicit-peptide-C-N-single-v1'
LACTAM_RULE = 'explicit-ASP.CG-LYS.NZ-delete-absent-ASP.OD2-single-v1'
AROMATIC_RULE = 'CCD-aromatic-Y-is-1.5-N-uses-explicit-order-v1'
OXT_RULE = 'absent-CCD-leaving-OXT-no-coordinate-completion-v1'
DIRECTION_SEMANTICS = 'sign((a-o) dot ((b-o) cross (c-o)))'
REFERENCE_CODES = tuple(('ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE LEU LYS MET '
                         'PHE PRO SER THR TRP TYR VAL DAL DPN DPR SAR MVA MLE '
                         'ORN ABA DAR DSG DAS DCY DGN DGL DHI DIL DLE DLY MED '
                         'DSN DTH DTR DTY DVA ACE NME').split())
_HYDROGEN = frozenset(('H', 'D', 'T'))
_NORMALIZED_VOLUME_EPS = 1e-6


@dataclass(frozen=True)
class ChemicalBridgePolicy:
    """All choices are required explicit booleans; no implicit acceptance."""

    accept_polymer_backbone: bool
    allow_unobserved_terminal_oxt: bool
    allow_asp_lys_lactam: bool

    def __post_init__(self):
        if any(type(value) is not bool for value in asdict(self).values()):
            raise DataValidationError('chemical bridge policies require explicit bools')


@dataclass(frozen=True)
class ReferenceAtom:
    name: str
    element: str
    formal_charge: int
    stereo: str
    leaving: bool
    ideal: tuple[float, float, float] | None


@dataclass(frozen=True)
class ReferenceBond:
    first: str
    second: str
    order: float
    raw_order: str
    aromatic: bool


@dataclass(frozen=True)
class ReferenceTemplate:
    code: str
    sha256: str
    component_type: str
    atoms: tuple[ReferenceAtom, ...]
    bonds: tuple[ReferenceBond, ...]


@dataclass(frozen=True)
class ReferenceLibrary:
    directory: str
    manifest_sha256: str
    templates: Mapping[str, ReferenceTemplate]


@dataclass(frozen=True)
class ChemicalComplex:
    graph: AtomGraph
    endpoint: BoundCoordinates
    stereo: StereoCondition
    target: TypedTarget
    provenance: dict
    coordinate_unit: str
    coordinate_frame: str

    def flow_condition(self, mode, *, retained_positions):
        """Use caller-supplied retained positions; never derive them here."""
        if mode not in ('glob', 'repair') or type(retained_positions) is not dict:
            raise DataValidationError('explicit glob/repair mode and retained-position dict required')
        if mode == 'glob' and retained_positions:
            raise DataValidationError('glob requires empty retained positions')
        if mode == 'repair' and not 0 < len(retained_positions) < len(self.graph.atoms):
            raise DataValidationError('repair requires retained and non-retained atoms')
        return FlowCondition(self.graph, dict(mode=mode, target=self.target,
                                             stereo=self.stereo,
                                             retained_positions=dict(retained_positions)))


def _text(row, category, field):
    tag = f'_{category}.{field}'
    value = read_cif_field(row, tag).text
    if value is None or not value.strip():
        raise DataValidationError(f'unknown or absent required CCD field {tag}')
    return value


def _flag(row, category, field):
    value = _text(row, category, field)
    if value not in ('Y', 'N'):
        raise DataValidationError(f'unknown CCD flag {field}: {value!r}')
    return value == 'Y'


def _reference(code, raw):
    parsed = parse_ccd_cif(raw, ccd_id=code)
    if not parsed.atoms or not parsed.bonds:
        raise DataValidationError(f'{code}: atom and bond categories are required')
    component_type = _text(parsed.component, 'chem_comp', 'type')
    atoms, all_names = [], set()
    for row in parsed.atoms:
        name = _text(row, 'chem_comp_atom', 'atom_id')
        element = _text(row, 'chem_comp_atom', 'type_symbol').upper()
        all_names.add(name)
        if element in _HYDROGEN:
            continue
        charge = _text(row, 'chem_comp_atom', 'charge')
        if re.fullmatch(r'[+-]?\d+', charge) is None:
            raise DataValidationError(f'{code}.{name}: CCD charge must be an explicit integer')
        stereo = _text(row, 'chem_comp_atom', 'pdbx_stereo_config')
        if stereo not in ('N', 'R', 'S'):
            raise DataValidationError(f'{code}.{name}: unsupported stereo token {stereo!r}')
        leaving = _flag(row, 'chem_comp_atom', 'pdbx_leaving_atom_flag')
        fields = [read_cif_field(row, f'_chem_comp_atom.pdbx_model_Cartn_{axis}_ideal').text
                  for axis in ('x', 'y', 'z')]
        ideal = None
        if all(value is not None for value in fields):
            try:
                ideal = tuple(float(value) for value in fields)
            except ValueError as error:
                raise DataValidationError(f'{code}.{name}: invalid ideal coordinates') from error
            if not all(math.isfinite(value) for value in ideal):
                raise DataValidationError(f'{code}.{name}: non-finite ideal coordinates')
        atoms.append(ReferenceAtom(name, element, int(charge), stereo, leaving, ideal))
    heavy = {atom.name for atom in atoms}
    bonds = []
    for row in parsed.bonds:
        first = _text(row, 'chem_comp_bond', 'atom_id_1')
        second = _text(row, 'chem_comp_bond', 'atom_id_2')
        if first not in all_names or second not in all_names:
            raise DataValidationError(f'{code}: bond references unknown CCD atom')
        if first not in heavy or second not in heavy:
            continue
        raw_order = _text(row, 'chem_comp_bond', 'value_order')
        aromatic = _flag(row, 'chem_comp_bond', 'pdbx_aromatic_flag')
        if raw_order not in ('SING', 'DOUB', 'TRIP', 'AROM'):
            raise DataValidationError(f'{code}: unsupported bond order {raw_order!r}')
        if raw_order == 'AROM' and not aromatic:
            raise DataValidationError(f'{code}: AROM order conflicts with non-aromatic flag')
        order = 1.5 if aromatic else {'SING': 1.0, 'DOUB': 2.0, 'TRIP': 3.0}[raw_order]
        bonds.append(ReferenceBond(first, second, order, raw_order, aromatic))
    return ReferenceTemplate(code, parsed.raw_sha256, component_type, tuple(atoms), tuple(bonds))


def load_reference_library(path) -> ReferenceLibrary:
    """Verify every manifest-declared CCD file before exposing any template.

    ``path`` is a directory with verification-manifest.json of the frozen
    ccd-bridge-verified-v1 schema. Bytes/identifiers and SHA-256 must match. Files
    are resolved only as <directory>/<code>.cif, never by following manifest
    absolute paths. Hash agreement is integrity evidence, not authentication or
    chemical admission. No downloader or fallback chemistry is invoked.
    """
    directory = Path(path).resolve()
    raw_manifest = (directory / 'verification-manifest.json').read_bytes()
    try:
        manifest = json.loads(raw_manifest)
    except (ValueError, UnicodeError) as error:
        raise DataValidationError('invalid reference manifest JSON') from error
    if not isinstance(manifest, dict) or manifest.get('schema') != 'ccd-bridge-verified-v1':
        raise DataValidationError('unsupported reference manifest schema')
    templates = {}
    for group in ('historical_files_verified', 'cap_downloads'):
        rows = manifest.get(group)
        if type(rows) is not list:
            raise DataValidationError(f'manifest requires {group} list')
        for row in rows:
            if type(row) is not dict:
                raise DataValidationError('manifest entries must be objects')
            code, digest, size = row.get('code'), row.get('sha256'), row.get('bytes')
            if type(code) is not str or code not in REFERENCE_CODES or code in templates:
                raise DataValidationError(f'unknown or duplicate reference code: {code!r}')
            if type(digest) is not str or re.fullmatch('[0-9a-f]{64}', digest) is None:
                raise DataValidationError(f'{code}: invalid manifest SHA-256')
            if type(size) is not int or size <= 0:
                raise DataValidationError(f'{code}: invalid manifest byte count')
            if group == 'historical_files_verified' and row.get('matched_original_receipt') is not True:
                raise DataValidationError(f'{code}: historical byte receipt is not verified')
            if group == 'cap_downloads' and (row.get('readback_verified') is not True or
                                             row.get('status') != 'complete'):
                raise DataValidationError(f'{code}: cap byte receipt is not complete')
            filename = directory / f'{code}.cif'
            if filename.resolve().parent != directory:
                raise DataValidationError(f'{code}: reference file escapes library directory')
            raw = filename.read_bytes()
            if len(raw) != size or hashlib.sha256(raw).hexdigest() != digest:
                raise DataValidationError(f'{code}: reference byte count or SHA-256 mismatch')
            templates[code] = _reference(code, raw)
    if not templates:
        raise DataValidationError('reference library is empty')
    return ReferenceLibrary(str(directory), hashlib.sha256(raw_manifest).hexdigest(),
                            MappingProxyType(templates))


def _residue_id(residue):
    # JSON encoding prevents collisions between opaque chain/record labels.
    return json.dumps([residue.chain, residue.number, residue.insertion_code,
                       residue.name, residue.record_type], separators=(',', ':'))


def _volume(points):
    origin, *neighbors = points
    vectors = [tuple(a - b for a, b in zip(point, origin)) for point in neighbors]
    a, b, c = vectors
    product = (a[0] * (b[1] * c[2] - b[2] * c[1])
               + a[1] * (b[2] * c[0] - b[0] * c[2])
               + a[2] * (b[0] * c[1] - b[1] * c[0]))
    lengths = [math.sqrt(sum(value * value for value in vector)) for vector in vectors]
    scale = math.prod(lengths)
    normalized = product / scale if scale else 0.0
    if (not math.isfinite(product) or not math.isfinite(normalized)
            or abs(normalized) <= _NORMALIZED_VOLUME_EPS):
        raise DataValidationError('degenerate or non-finite ordered tetrahedron')
    return product, normalized, 1 if product > 0 else -1


def _polymer_endpoints(first, second, templates):
    if first.residue == second.residue or first.name != 'C' or second.name != 'N':
        return False
    left, right = templates[first.residue], templates[second.residue]
    return ((left.code == 'ACE' or 'PEPTIDE LINKING' in left.component_type.upper())
            and (right.code == 'NME' or 'PEPTIDE LINKING' in right.component_type.upper()))


def build_chemical_complex(sample, library, *, policy) -> ChemicalComplex:
    """Convert one observed sample under explicit, versioned reference policies.

    Graph and coordinate rows preserve peptide PDB atom order after H/D/T
    removal. File-adjacent backbone bonds require caller acceptance, continuous
    integer numbering, blank insertion codes and no TER. Other peptide C--N
    bonds need explicit PDB connectivity; unsupported crosslinks fail. Unjoined
    components fail rather than appearing as one molecule. All target heavy
    atoms are selected without ligand/contact-dependent pocket cropping.
    """
    if not isinstance(sample, ParsedComplex) or not isinstance(library, ReferenceLibrary):
        raise DataValidationError('ParsedComplex and loaded ReferenceLibrary required')
    if type(policy) is not ChemicalBridgePolicy:
        raise DataValidationError('explicit ChemicalBridgePolicy required')
    peptide, receptor = sample.peptide, sample.receptor
    residues = tuple(peptide.residues)
    if not residues or len(set(residues)) != len(residues):
        raise DataValidationError('peptide residues must be nonempty and uniquely identified')
    all_records = tuple(peptide.atoms) + tuple(receptor.atoms)
    all_serials = {atom.serial: atom for atom in all_records}
    if len(all_serials) != len(all_records):
        raise DataValidationError('PDB atom serials must be unique across selected chains')
    if set(atom.residue for atom in peptide.atoms) != set(residues):
        raise DataValidationError('peptide atom/residue membership is inconsistent')
    if any(residue.chain != peptide.chain_id for residue in residues):
        raise DataValidationError('peptide residue chain identity is inconsistent')
    expected_indices = tuple(residues.index(atom.residue) for atom in peptide.atoms)
    if tuple(peptide.atom_residue_indices) != expected_indices:
        raise DataValidationError('peptide atom-to-residue mapping is inconsistent')
    observed_order = tuple(dict.fromkeys(atom.residue for atom in peptide.atoms))
    if observed_order != residues or expected_indices != tuple(sorted(expected_indices)):
        raise DataValidationError('peptide residue order must follow contiguous file atom rows')

    templates, reference_atoms, observed = {}, {}, {}
    for residue in residues:
        if residue.name not in library.templates:
            raise DataValidationError(f'unknown ligand template {residue.name!r}')
        template = library.templates[residue.name]
        templates[residue] = template
        reference_atoms[residue] = {atom.name: atom for atom in template.atoms}
        observed[residue] = {}
    heavy = tuple(atom for atom in peptide.atoms if atom.element.upper() not in _HYDROGEN)
    target_records = tuple(atom for atom in receptor.atoms if atom.element.upper() not in _HYDROGEN)
    if not heavy or not target_records:
        raise DataValidationError('ligand and target must each contain heavy atoms')
    for atom in heavy:
        names = observed[atom.residue]
        if atom.name in names:
            raise DataValidationError('duplicate observed atom name in ligand residue')
        ref = reference_atoms[atom.residue].get(atom.name)
        if ref is None or ref.element != atom.element.upper():
            raise DataValidationError(f'unknown/mismatched heavy atom {atom.residue.name}.{atom.name}')
        names[atom.name] = atom
    indices = {atom.serial: i for i, atom in enumerate(heavy)}
    peptide_serials = {atom.serial for atom in peptide.atoms}
    target_serials = {atom.serial for atom in receptor.atoms}
    bond_rows, bond_evidence, reactions = {}, [], []
    removed_od2 = set()
    outgoing_carbonyl = set()
    occupied_ports = {}

    def connect(first, second, order, rule, origin, evidence):
        i, j = indices[first.serial], indices[second.serial]
        key = (min(i, j), max(i, j))
        if i == j:
            raise DataValidationError('self connection is invalid')
        if origin == 'connection':
            for endpoint_index, partner in ((i, j), (j, i)):
                if endpoint_index in occupied_ports and occupied_ports[endpoint_index] != partner:
                    raise DataValidationError('inter-residue reaction/polymer port already occupied')
                occupied_ports[endpoint_index] = partner
        if key in bond_rows and bond_rows[key].order != order:
            raise DataValidationError('explicit connection conflicts with reference bond order')
        if key not in bond_rows:
            bond_rows[key] = Bond(key[0], key[1], order, rule, origin)
        bond_evidence.append(dict(first=key[0], second=key[1], order=order,
                                  rule=rule, evidence=evidence))

    # Explicit connectivity is evaluated before the only non-leaving-atom
    # deletion exception. No absence is excused by a geometric hypothesis.
    connections = getattr(sample, 'connections', ())
    for connection in connections:
        first = all_serials.get(connection.first_serial)
        second = all_serials.get(connection.second_serial)
        if first is None or second is None or connection.source not in ('CONECT', 'LINK', 'SSBOND'):
            raise DataValidationError('connection endpoints/source are not selected explicit PDB records')
        declared_order = getattr(connection, 'order', None)
        if declared_order is not None and (type(declared_order) is not int or declared_order not in (1, 2, 3)):
            raise DataValidationError('explicit PDB bond order must be unknown or integer 1/2/3')
        if ((first.serial in peptide_serials and second.serial in target_serials)
                or (second.serial in peptide_serials and first.serial in target_serials)):
            raise DataValidationError('target-ligand covalent connections are unsupported')
        if first.serial not in peptide_serials or second.serial not in peptide_serials:
            continue
        if first.element.upper() in _HYDROGEN or second.element.upper() in _HYDROGEN:
            continue
        evidence = dict(source=connection.source, declared_order=declared_order,
                        pdb_serials=[first.serial, second.serial])
        if first.residue == second.residue:
            matching = [bond for bond in templates[first.residue].bonds
                        if {bond.first, bond.second} == {first.name, second.name}]
            if len(matching) != 1:
                raise DataValidationError('explicit intra-residue connection lacks a CCD bond')
            if declared_order is not None and declared_order != matching[0].order:
                raise DataValidationError('explicit bond order conflicts with CCD; aromatic/Kekule conversion unsupported')
            connect(first, second, matching[0].order, 'CCD-explicit-confirmation', 'template', evidence)
            continue
        if _polymer_endpoints(second, first, templates):
            first, second = second, first
        if _polymer_endpoints(first, second, templates):
            if connection.source == 'SSBOND':
                raise DataValidationError('SSBOND cannot declare a peptide C-N connection')
            if declared_order is not None and declared_order != 1:
                raise DataValidationError('explicit bond order conflicts with single peptide rule')
            connect(first, second, 1.0, EXPLICIT_PEPTIDE_RULE, 'connection', evidence)
            outgoing_carbonyl.add(first.residue)
            continue
        if (first.residue.name, first.name) == ('LYS', 'NZ'):
            first, second = second, first
        if ((first.residue.name, first.name) == ('ASP', 'CG')
                and (second.residue.name, second.name) == ('LYS', 'NZ')):
            if not policy.allow_asp_lys_lactam or connection.source == 'SSBOND':
                raise DataValidationError('ASP-LYS lactam requires explicit accepted reaction policy')
            if declared_order is not None and declared_order != 1:
                raise DataValidationError('explicit bond order conflicts with single lactam rule')
            if 'OD2' in observed[first.residue]:
                raise DataValidationError('ASP-LYS lactam rule requires absent ASP.OD2')
            atoms = reference_atoms[first.residue]
            ref_bonds = {(frozenset((bond.first, bond.second)), bond.order)
                         for bond in templates[first.residue].bonds}
            if ('OD2' not in atoms or atoms['OD2'].element != 'O' or atoms['OD2'].leaving
                    or (frozenset(('CG', 'OD2')), 1.0) not in ref_bonds
                    or (frozenset(('CG', 'OD1')), 2.0) not in ref_bonds):
                raise DataValidationError('ASP CCD does not match the frozen lactam reaction premise')
            if 'OD1' not in observed[first.residue]:
                raise DataValidationError('lactam reaction still requires observed ASP.OD1')
            removed_od2.add(first.residue)
            connect(first, second, 1.0, LACTAM_RULE, 'connection', evidence)
            reactions.append(dict(rule=LACTAM_RULE, residue=_residue_id(first.residue),
                                  removed_unobserved_atom='OD2', ccd_leaving_flag='N',
                                  template_sha256=templates[first.residue].sha256,
                                  evidence=evidence, chemical_review='not-independent-chemical-admission'))
            continue
        raise DataValidationError(f'unsupported explicit crosslink: {first.residue.name}.{first.name}'
                                  f'--{second.residue.name}.{second.name}')

    breaks = tuple(getattr(peptide, 'break_after', ()))
    if any(residue not in residues for residue in breaks):
        raise DataValidationError('TER break refers to an unknown peptide residue')
    for left, right in zip(residues, residues[1:]):
        first, second = observed[left].get('C'), observed[right].get('N')
        contiguous = (left.chain == right.chain and not left.insertion_code
                      and not right.insertion_code and right.number == left.number + 1
                      and left not in breaks)
        if (policy.accept_polymer_backbone and contiguous and first is not None
                and second is not None and _polymer_endpoints(first, second, templates)):
            connect(first, second, 1.0, POLYMER_RULE, 'connection',
                    dict(file_adjacent_residues=[_residue_id(left), _residue_id(right)],
                         pdb_serials=[first.serial, second.serial], no_TER=True))
            outgoing_carbonyl.add(left)

    omissions = []
    for residue in residues:
        names, refs = observed[residue], reference_atoms[residue]
        for name in sorted(refs.keys() - names.keys()):
            if name == 'OD2' and residue in removed_od2:
                continue
            if name == 'OXT' and refs[name].leaving:
                internal = residue in outgoing_carbonyl
                if not internal and not policy.allow_unobserved_terminal_oxt:
                    raise DataValidationError('unobserved terminal OXT requires an explicit policy')
                omissions.append(dict(residue=_residue_id(residue), atom='OXT', rule=OXT_RULE,
                                      reason='polymer-leaving-atom' if internal else
                                             'unobserved-reference-terminal-group',
                                      coordinates_completed=False))
                continue
            raise DataValidationError(f'missing required heavy atom {residue.name}.{name}')
        if residue in outgoing_carbonyl and 'OXT' in names:
            raise DataValidationError('observed OXT conflicts with outgoing peptide carbonyl bond')
        for bond in templates[residue].bonds:
            if bond.first in names and bond.second in names:
                connect(names[bond.first], names[bond.second], bond.order,
                        'CCD-heavy-template', 'template',
                        dict(ccd_id=residue.name, sha256=templates[residue].sha256,
                             raw_order=bond.raw_order, aromatic=bond.aromatic,
                             aromatic_rule=AROMATIC_RULE))

    atoms = tuple(Atom(index, _residue_id(atom.residue), atom.name, atom.element.upper(),
                       reference_atoms[atom.residue][atom.name].formal_charge,
                       reference_atoms[atom.residue][atom.name].stereo, '', atom.residue.name)
                  for index, atom in enumerate(heavy))
    graph = AtomGraph(atoms, tuple(bond_rows[key] for key in sorted(bond_rows)))
    adjacency = {i: set() for i in range(len(atoms))}
    for bond in graph.bonds:
        adjacency[bond.first].add(bond.second)
        adjacency[bond.second].add(bond.first)
    reached, pending = set(), [0]
    while pending:
        i = pending.pop()
        if i not in reached:
            reached.add(i)
            pending.extend(adjacency[i] - reached)
    if len(reached) != len(atoms):
        raise DataValidationError('disconnected ligand: undeclared connection, TER or numbering gap')
    endpoint = bind_atom_coordinates(graph, tuple(AtomCoordinate(atom, record.coordinates)
                                                 for atom, record in zip(atoms, heavy)))
    graph_digest = hashlib.sha256(json.dumps(asdict(graph), sort_keys=True,
                                            separators=(',', ':')).encode()).hexdigest()
    centers, endpoint_checks = [], []
    for i, record in enumerate(heavy):
        reference = reference_atoms[record.residue][record.name]
        if reference.stereo not in ('R', 'S'):
            continue
        neighbors = sorted(adjacency[i], key=lambda j: (heavy[j].name, atoms[j].unit))
        if len(neighbors) not in (3, 4) or any(heavy[j].residue != record.residue for j in neighbors):
            raise DataValidationError('CCD stereo center requires 3/4 actual intratemplate heavy neighbors')
        selected = tuple(neighbors[:3])
        ordered_names = [record.name] + [heavy[j].name for j in selected]
        ideal = [reference_atoms[record.residue][name].ideal for name in ordered_names]
        if any(point is None for point in ideal):
            raise DataValidationError(f'{record.residue.name}.{record.name}: missing CCD ideal geometry')
        product, normalized, direction = _volume(ideal)
        evidence = dict(scope='numerical-reference-and-graph-mapping-only-not-chemical-admission',
                        ccd_id=record.residue.name, ccd_sha256=templates[record.residue].sha256,
                        ideal_coordinate_fields='_chem_comp_atom.pdbx_model_Cartn_{x,y,z}_ideal',
                        ordered_atom_names=ordered_names, ideal_coordinates=ideal,
                        ordering='lexicographic actual heavy-neighbor atom names; first three',
                        omitted_heavy_neighbors=[heavy[j].name for j in neighbors[3:]],
                        hydrogen_policy='explicit H/D/T removed; no coordinates invented',
                        ccd_stereo_annotation=reference.stereo,
                        sign_source='CCD ideal coordinates only; not R/S conversion',
                        triple_product=product, normalized_triple_product=normalized,
                        degeneracy_threshold=_NORMALIZED_VOLUME_EPS)
        centers.append(StereoCenterDeclaration(
            center=i, neighbors=selected, direction=direction,
            direction_semantics=DIRECTION_SEMANTICS,
            label_source=f'CCD:{record.residue.name}:sha256:{templates[record.residue].sha256}:ideal',
            review_status='verified', verification_evidence=json.dumps(evidence, sort_keys=True)))
        # Independent consistency rejection: never change the reference label.
        try:
            endpoint_product, endpoint_normalized, endpoint_sign = _volume(
                [endpoint.coordinates[j] for j in (i,) + selected])
        except DataValidationError as error:
            raise DataValidationError(f'endpoint stereo degeneracy at {record.residue.name}.{record.name}') from error
        if endpoint_sign != direction:
            raise DataValidationError(f'endpoint stereo contradicts CCD ideal sign at '
                                      f'{record.residue.name}.{record.name}')
        endpoint_checks.append(dict(center=i, neighbors=list(selected),
                                    triple_product=endpoint_product,
                                    normalized_triple_product=endpoint_normalized,
                                    reference_direction=direction, endpoint_sign=endpoint_sign))
    if not centers:
        raise DataValidationError('unsupported no-center ligand (including all-gly): no stereo labels fabricated')
    stereo = StereoCondition(atom_count=len(atoms), graph_identity=f'sha256:{graph_digest}',
                             indexing_description='zero-based selected peptide PDB atom order after H/D/T removal',
                             centers=tuple(centers))
    frame_identity = json.dumps([sample.source, sample.archive_member, sample.sample_id,
                                sample.model, sample.pdb_sha256], separators=(',', ':'))
    coordinate_frame = 'observed-PDB:' + hashlib.sha256(frame_identity.encode()).hexdigest()
    target = TypedTarget(
        coordinates=tuple(atom.coordinates for atom in target_records), coordinate_unit='angstrom',
        coordinate_frame=coordinate_frame, elements=tuple(atom.element.upper() for atom in target_records),
        residue_types=tuple(atom.residue.name for atom in target_records),
        interface_mask=(True,) * len(target_records), interface_source='user-declared',
        atom_ids=None, residue_ids=None, main_side_chain=None, bonds=None, formal_charges=None,
        aromatic=None, hydrogen_bond_donor=None, hydrogen_bond_acceptor=None)
    provenance = dict(
        schema=BRIDGE_VERSION, sample_id=sample.sample_id, source=sample.source, split=sample.split,
        archive_member=sample.archive_member, source_md5=sample.source_md5,
        pdb_sha256=sample.pdb_sha256, model=sample.model,
        reference_manifest_sha256=library.manifest_sha256,
        reference_hashes={residue.name: templates[residue].sha256 for residue in residues},
        graph_sha256=graph_digest, policies=asdict(policy),
        rules=dict(polymer=POLYMER_RULE, explicit_peptide=EXPLICIT_PEPTIDE_RULE,
                   aromatic=AROMATIC_RULE, oxt=OXT_RULE, lactam=LACTAM_RULE),
        ligand_atom_mapping=[dict(index=i, pdb_serial=atom.serial, atom_name=atom.name,
                                  residue=asdict(atom.residue), altloc=atom.altloc,
                                  element_inferred=atom.element_inferred)
                             for i, atom in enumerate(heavy)],
        target_atom_mapping=[dict(index=i, pdb_serial=atom.serial, atom_name=atom.name,
                                  residue=asdict(atom.residue), altloc=atom.altloc,
                                  element_inferred=atom.element_inferred)
                             for i, atom in enumerate(target_records)],
        stripped_hydrogen_serials=[atom.serial for atom in all_records if atom.element.upper() in _HYDROGEN],
        ligand_stripped_hydrogen_serials=[atom.serial for atom in peptide.atoms
                                         if atom.element.upper() in _HYDROGEN],
        omitted_reference_atoms=omissions, reactions=reactions, bond_evidence=bond_evidence,
        explicit_connections=[asdict(connection) for connection in connections],
        ter_break_after=[asdict(residue) for residue in breaks],
        endpoint_stereo_validation=endpoint_checks,
        target_mask_policy='all receptor heavy atoms; independent of ligand coordinates and contacts',
        charge_policy='explicit CCD reference integer charges; not final protonation assignment',
        stereo_review_scope='CCD numerical sign and actual graph mapping only; no independent chemical admission',
        coordinate_unit='angstrom', coordinate_frame=coordinate_frame,
        status='experimental-structural-bridge-not-training-admission')
    return ChemicalComplex(graph, endpoint, stereo, target, provenance, 'angstrom', coordinate_frame)
