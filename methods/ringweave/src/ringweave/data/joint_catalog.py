"""Frozen standard-AA heavy-atom recipes for the joint-flow V1 state.

These recipes do not certify chemistry, hydrogens, protonation or geometry.
Reference CCD bytes are loaded by the existing ``load_reference_library``;
this module only compiles their explicit heavy atoms/bonds and independent
ideal-coordinate handedness.  Endpoint coordinates never supply stereo labels.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
from numbers import Real
import re

from ..chemistry.expansion import Atom, AtomGraph, Bond
from ..flow.joint_schema import JointLayout
from .chemical_bridge import (
    ChemicalComplex, ReferenceAtom, ReferenceBond, ReferenceLibrary, ReferenceTemplate,
)
from .records import DataValidationError


STANDARD_RESIDUE_CODES = tuple(
    'ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE LEU LYS MET PHE PRO SER THR TRP TYR VAL'.split())
RECIPE_VERSION = 'joint-heavy-HT-SS-v1'
CATALOG_SCOPE = 'standard-amino-acid-subset-heavy-recipe-not-chemical-admission'
BACKBONE_SOURCE = RECIPE_VERSION + ':backbone-C-N-delete-donor-OXT'
HT_SOURCE = RECIPE_VERSION + ':HT-C-N-delete-donor-OXT'
SS_SOURCE = RECIPE_VERSION + ':SS-SG-SG'


class InvalidJointEndpoint(DataValidationError):
    """Invalid generated endpoint, distinct from broken catalog/configuration."""


_SIDECHAIN_NAMES = {
    'ALA': 'CB', 'ARG': 'CB CG CD NE CZ NH1 NH2', 'ASN': 'CB CG OD1 ND2',
    'ASP': 'CB CG OD1 OD2', 'CYS': 'CB SG', 'GLN': 'CB CG CD OE1 NE2',
    'GLU': 'CB CG CD OE1 OE2', 'GLY': '', 'HIS': 'CB CG ND1 CD2 CE1 NE2',
    'ILE': 'CB CG1 CG2 CD1', 'LEU': 'CB CG CD1 CD2', 'LYS': 'CB CG CD CE NZ',
    'MET': 'CB CG SD CE', 'PHE': 'CB CG CD1 CD2 CE1 CE2 CZ', 'PRO': 'CB CG CD',
    'SER': 'CB OG', 'THR': 'CB OG1 CG2', 'TRP': 'CB CG CD1 CD2 NE1 CE2 CE3 CZ2 CZ3 CH2',
    'TYR': 'CB CG CD1 CD2 CE1 CE2 CZ OH', 'VAL': 'CB CG1 CG2',
}


def _digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                     allow_nan=False).encode()).hexdigest()


def _sha(value, label):
    if type(value) is not str or re.fullmatch('[0-9a-f]{64}', value) is None:
        raise DataValidationError(f'{label} must be an explicit lowercase SHA-256')


def _point(value, label):
    if (type(value) is not tuple or len(value) != 3
            or any(isinstance(v, bool) or not isinstance(v, Real) or not math.isfinite(v)
                   for v in value)):
        raise DataValidationError(f'{label}: complete finite ideal/endpoint coordinates required')
    return value


def _direction(points):
    origin, *neighbors = points
    a, b, c = [tuple(x - y for x, y in zip(point, origin)) for point in neighbors]
    product = (a[0] * (b[1] * c[2] - b[2] * c[1])
               + a[1] * (b[2] * c[0] - b[0] * c[2])
               + a[2] * (b[0] * c[1] - b[1] * c[0]))
    scale = math.prod(math.sqrt(sum(x * x for x in vector)) for vector in (a, b, c))
    normalized = product / scale if scale else 0.0
    if not math.isfinite(normalized) or abs(normalized) <= 1e-6:
        raise DataValidationError('degenerate or non-finite ordered tetrahedron')
    return 1 if product > 0 else -1


def _validated_reference(template):
    if type(template) is not ReferenceTemplate or template.code not in STANDARD_RESIDUE_CODES:
        raise DataValidationError('explicit standard amino-acid ReferenceTemplate required')
    code = template.code
    _sha(template.sha256, f'{code} source digest')
    allowed_types = ('L-PEPTIDE LINKING', 'PEPTIDE LINKING') if code == 'GLY' else ('L-PEPTIDE LINKING',)
    if type(template.component_type) is not str or template.component_type.upper() not in allowed_types:
        raise DataValidationError(f'{code}: standard L/GLY peptide component type required')
    if (type(template.atoms) is not tuple or not template.atoms
            or any(type(atom) is not ReferenceAtom for atom in template.atoms)):
        raise DataValidationError(f'{code}: explicit immutable heavy ReferenceAtoms required')
    names = []
    for atom in template.atoms:
        if type(atom.name) is not str or not atom.name or atom.name.strip() != atom.name:
            raise DataValidationError(f'{code}: invalid atom name')
        names.append(atom.name)
    required = set('N CA C O OXT'.split() + _SIDECHAIN_NAMES[code].split())
    if len(set(names)) != len(names) or set(names) != required:
        raise DataValidationError(f'{code}: missing, duplicate or unsupported heavy atom inventory')
    expected_centers = set() if code == 'GLY' else {'CA', 'CB'} if code in ('ILE', 'THR') else {'CA'}
    for atom in template.atoms:
        if atom.element != atom.name[0] or atom.element not in ('C', 'N', 'O', 'S'):
            raise DataValidationError(f'{code}.{atom.name}: mismatched explicit heavy element')
        if type(atom.formal_charge) is not int or type(atom.leaving) is not bool:
            raise DataValidationError(f'{code}.{atom.name}: explicit charge and leaving flag required')
        if atom.stereo not in (('R', 'S') if atom.name in expected_centers else ('N',)):
            raise DataValidationError(f'{code}.{atom.name}: missing or unsupported stereo annotation')
        if atom.leaving != (atom.name == 'OXT'):
            raise DataValidationError(f'{code}.{atom.name}: unsupported heavy leaving-atom recipe')
        _point(atom.ideal, f'{code}.{atom.name}')
    if (type(template.bonds) is not tuple or not template.bonds
            or any(type(bond) is not ReferenceBond for bond in template.bonds)):
        raise DataValidationError(f'{code}: explicit immutable ReferenceBonds required')
    pairs = {}
    adjacency = {name: set() for name in names}
    for bond in template.bonds:
        if (type(bond.first) is not str or type(bond.second) is not str
                or bond.first not in required or bond.second not in required or bond.first == bond.second):
            raise DataValidationError(f'{code}: bond references unknown or identical atoms')
        pair = tuple(sorted((bond.first, bond.second)))
        if pair in pairs:
            raise DataValidationError(f'{code}: duplicate reference bond')
        if (isinstance(bond.order, bool) or not isinstance(bond.order, Real)
                or bond.order not in (1., 1.5, 2., 3.) or type(bond.aromatic) is not bool
                or bond.raw_order not in ('SING', 'DOUB', 'TRIP', 'AROM')):
            raise DataValidationError(f'{code}: missing or unsupported bond metadata')
        expected = 1.5 if bond.aromatic else {'SING': 1., 'DOUB': 2., 'TRIP': 3.}.get(bond.raw_order)
        if bond.order != expected:
            raise DataValidationError(f'{code}: inconsistent aromatic/order metadata')
        pairs[pair] = bond.order
        adjacency[bond.first].add(bond.second)
        adjacency[bond.second].add(bond.first)
    for first, second, order in (('N', 'CA', 1.), ('CA', 'C', 1.), ('C', 'O', 2.), ('C', 'OXT', 1.)):
        if pairs.get(tuple(sorted((first, second)))) != order:
            raise DataValidationError(f'{code}: missing required explicit backbone/OXT bond')
    if adjacency['OXT'] != {'C'}:
        raise DataValidationError(f'{code}: OXT may only bind the donor carbonyl')
    if code == 'CYS' and (adjacency['SG'] != {'CB'} or pairs.get(('CB', 'SG')) != 1.):
        raise DataValidationError('CYS: missing explicit CB-SG single-bond port premise')
    reached, pending = set(), ['N']
    while pending:
        current = pending.pop()
        if current not in reached:
            reached.add(current)
            pending.extend(adjacency[current] - reached)
    if reached != required:
        raise DataValidationError(f'{code}: reference heavy graph is disconnected')
    return adjacency


@dataclass(frozen=True)
class JointTemplate:
    code: str
    source_sha256: str
    component_type: str
    atoms: tuple[ReferenceAtom, ...]
    bonds: tuple[ReferenceBond, ...]
    ports: tuple[tuple[str, str], ...]
    tetrahedra: tuple[tuple[str, str, str, str], ...]
    signs: tuple[int, ...]

    def __post_init__(self):
        reference = ReferenceTemplate(self.code, self.source_sha256, self.component_type,
                                      self.atoms, self.bonds)
        adjacency = _validated_reference(reference)
        if tuple(atom.name for atom in self.atoms) != tuple(sorted(adjacency)):
            raise DataValidationError('compiled template atoms must have canonical name order')
        ports = (('N', 'N'), ('C', 'C')) + ((('SG', 'SG'),) if self.code == 'CYS' else ())
        if self.ports != ports:
            raise DataValidationError('compiled template requires exact N/C/SG ports')
        points = {atom.name: atom.ideal for atom in self.atoms}
        tetrahedra = []
        for atom in self.atoms:
            if atom.stereo in ('R', 'S'):
                neighbors = tuple(sorted(adjacency[atom.name]))
                if len(neighbors) not in (3, 4) or 'OXT' in neighbors:
                    raise DataValidationError('stereo requires 3/4 stable intratemplate heavy neighbors')
                tetrahedra.append((atom.name,) + neighbors[:3])
        expected_tetrahedra = tuple(tetrahedra)
        expected_signs = tuple(_direction([points[name] for name in tetra]) for tetra in tetrahedra)
        if (type(self.tetrahedra) is not tuple or self.tetrahedra != expected_tetrahedra
                or type(self.signs) is not tuple or any(type(sign) is not int for sign in self.signs)
                or self.signs != expected_signs):
            raise DataValidationError('stereo must match independent ordered CCD ideal geometry')


@dataclass(frozen=True)
class DecodedJointGraph:
    graph: AtomGraph
    slot_indices: tuple[int, ...]
    residue_codes: tuple[str, ...]
    closure: tuple[str, int, int]


@dataclass(frozen=True)
class CurrentChemistry:
    bonds: tuple[tuple[int, int, float], ...]
    tetrahedra: tuple[tuple[int, int, int, int], ...]
    signs: tuple[int, ...]


@dataclass(frozen=True)
class BoundJointEndpoint:
    """Slots and coordinates correspond to SOURCE graph rows, not decoder rows."""
    tokens: tuple[int, ...]
    slot_indices: tuple[int, ...]
    coordinates: tuple[tuple[float, float, float], ...]
    coordinate_unit: str
    coordinate_frame: str

    def canonicalized(self, catalog: JointCatalog) -> BoundJointEndpoint:
        """Order rows by this layout's decoder, NOT by molecular equivalence.

        HT rotations/anchors and source row identities remain the caller's
        explicit provenance; this is only a display/training row permutation.
        """
        decoded = catalog.decode_endpoint(self.tokens)
        if (len(self.slot_indices) != len(self.coordinates)
                or len(set(self.slot_indices)) != len(self.slot_indices)
                or set(self.slot_indices) != set(decoded.slot_indices)):
            raise DataValidationError('endpoint slots must bijectively cover the decoder atoms')
        points = dict(zip(self.slot_indices, self.coordinates))
        return BoundJointEndpoint(self.tokens, decoded.slot_indices,
                                  tuple(points[slot] for slot in decoded.slot_indices),
                                  self.coordinate_unit, self.coordinate_frame)


def _catalog_payload(templates, manifest_sha256, recipe_version, scope):
    return dict(schema='joint-catalog-v1', templates=[asdict(template) for template in templates],
                reference_manifest_sha256=manifest_sha256, recipe_version=recipe_version,
                scope=scope, stereo_order='center; lexicographic heavy neighbors, first three',
                sign_source='independent-CCD-ideal-coordinates-only',
                direction_semantics='sign((a-o) dot ((b-o) cross (c-o)))')


@dataclass(frozen=True)
class JointCatalog:
    layout: JointLayout
    templates: tuple[JointTemplate, ...]
    reference_manifest_sha256: str
    recipe_version: str = RECIPE_VERSION
    scope: str = CATALOG_SCOPE

    def __post_init__(self):
        if type(self.layout) is not JointLayout:
            raise DataValidationError('JointLayout required')
        if (type(self.templates) is not tuple or not self.templates
                or any(type(template) is not JointTemplate for template in self.templates)
                or tuple(template.code for template in self.templates) != self.layout.residue_codes):
            raise DataValidationError('immutable compiled templates must match layout codes and order')
        _sha(self.reference_manifest_sha256, 'reference manifest digest')
        if self.recipe_version != RECIPE_VERSION or self.scope != CATALOG_SCOPE:
            raise DataValidationError('unsupported joint heavy recipe version/scope')
        keys = tuple((template.code, atom.name) for template in self.templates for atom in template.atoms)
        if self.layout.atom_keys != keys:
            raise DataValidationError('layout atom slots do not match the compiled template inventory')
        if self.layout.catalog_sha256 != _digest(_catalog_payload(
                self.templates, self.reference_manifest_sha256, self.recipe_version, self.scope)):
            raise DataValidationError('layout/catalog SHA-256 mismatch')

    @property
    def atom_keys(self):
        return self.layout.atom_keys

    def _slots(self):
        return {key: index for index, key in enumerate(self.atom_keys)}

    def decode_endpoint(self, tokens: tuple[int, ...]) -> DecodedJointGraph:
        try:
            self.layout.validate_tokens(tokens, allow_mask=False)
        except ValueError as error:
            raise InvalidJointEndpoint(str(error)) from error
        codes = tuple(self.layout.residue_codes[token] for token in tokens[:-1]
                      if token != self.layout.pad_token)
        closure = self.layout.closure_choices[tokens[-1]]
        templates = {template.code: template for template in self.templates}
        local_slots, width = self._slots(), len(self.atom_keys)
        atoms, slots, indices, bonds = [], [], {}, []
        for residue, code in enumerate(codes):
            for atom in templates[code].atoms:
                if atom.name == 'OXT' and (closure[0] == 'HT' or residue < len(codes) - 1):
                    continue  # The only authorized heavy-atom reaction deletion.
                index = len(atoms)
                indices[residue, atom.name] = index
                atoms.append(Atom(index, f'residue:{residue}', atom.name, atom.element,
                                  atom.formal_charge, atom.stereo, '', code))
                slots.append(residue * width + local_slots[code, atom.name])
        for residue, code in enumerate(codes):
            for bond in templates[code].bonds:
                first, second = indices.get((residue, bond.first)), indices.get((residue, bond.second))
                if first is None or second is None:
                    if 'OXT' not in (bond.first, bond.second):
                        raise DataValidationError('catalog bond lost a non-leaving heavy atom')
                    continue
                bonds.append(Bond(min(first, second), max(first, second), bond.order,
                                  f'CCD:{code}:sha256:{templates[code].source_sha256}', 'template'))

        def connect(left, left_name, right, right_name, source):
            first, second = indices[left, left_name], indices[right, right_name]
            bonds.append(Bond(min(first, second), max(first, second), 1., source, 'connection'))

        for residue in range(len(codes) - 1):
            connect(residue, 'C', residue + 1, 'N', BACKBONE_SOURCE)
        if closure[0] == 'HT':
            connect(len(codes) - 1, 'C', 0, 'N', HT_SOURCE)
        else:
            connect(closure[1], 'SG', closure[2], 'SG', SS_SOURCE)
        bonds.sort(key=lambda bond: (bond.first, bond.second))
        if len({(bond.first, bond.second) for bond in bonds}) != len(bonds):
            raise InvalidJointEndpoint('reaction creates a duplicate bond')
        return DecodedJointGraph(AtomGraph(tuple(atoms), tuple(bonds)), tuple(slots), codes, closure)

    def current_chemistry(self, tokens: tuple[int, ...]) -> CurrentChemistry:
        """Use only current identities; tolerate invalid intermediate combinations.

        OXT edges are omitted until a known SS closure and a known PAD suffix
        establish a free C terminus.  Unknown length never activates an HT edge.
        Unknown identities never activate their real template bonds or stereo.
        """
        self.layout.validate_tokens(tokens, allow_mask=True)
        residues, closure_token = tokens[:-1], tokens[-1]
        real = {i: self.templates[token] for i, token in enumerate(residues)
                if token < self.layout.pad_token}
        closure = (None if closure_token == self.layout.closure_mask_token
                   else self.layout.closure_choices[closure_token])
        local_slots, width = self._slots(), len(self.atom_keys)

        def slot(residue, name):
            return residue * width + local_slots[real[residue].code, name]

        bonds, tetrahedra, signs = [], [], []

        def connect(first, second, order):
            bonds.append((min(first, second), max(first, second), float(order)))

        for residue, template in real.items():
            terminal_oxt = (closure is not None and closure[0] == 'SS'
                            and self.layout.pad_token not in residues[:residue]
                            and all(token == self.layout.pad_token for token in residues[residue + 1:]))
            for bond in template.bonds:
                if 'OXT' not in (bond.first, bond.second) or terminal_oxt:
                    connect(slot(residue, bond.first), slot(residue, bond.second), bond.order)
            tetrahedra.extend(tuple(slot(residue, name) for name in tetra) for tetra in template.tetrahedra)
            signs.extend(template.signs)
            if residue + 1 in real:
                connect(slot(residue, 'C'), slot(residue + 1, 'N'), 1.)
        if closure is not None and closure[0] == 'SS':
            first, second = closure[1:]
            if (first in real and second in real and real[first].code == real[second].code == 'CYS'
                    and self.layout.pad_token not in residues[:second + 1]):
                connect(slot(first, 'SG'), slot(second, 'SG'), 1.)
        elif closure is not None and closure[0] == 'HT' and self.layout.residue_mask_token not in residues:
            # Decode validation is deliberately NOT applied to partial chemistry.
            length = residues.index(self.layout.pad_token) if self.layout.pad_token in residues else len(residues)
            if length and all(token == self.layout.pad_token for token in residues[length:]):
                connect(slot(length - 1, 'C'), slot(0, 'N'), 1.)
        return CurrentChemistry(tuple(sorted(bonds)), tuple(tetrahedra), tuple(signs))

    def _encode_graph(self, graph, unit_order):
        if (type(graph) is not AtomGraph or type(graph.atoms) is not tuple or not graph.atoms
                or type(graph.bonds) is not tuple):
            raise DataValidationError('explicit nonempty immutable AtomGraph required')
        if (type(unit_order) is not tuple or not unit_order
                or any(type(unit) is not str or not unit for unit in unit_order)
                or len(set(unit_order)) != len(unit_order)):
            raise DataValidationError('explicit unique N-to-C unit_order tuple required')
        if not self.layout.min_residues <= len(unit_order) <= self.layout.max_residues:
            raise DataValidationError('source length outside explicit min/max bounds')
        positions = {unit: i for i, unit in enumerate(unit_order)}
        codes, source_by_key = {}, {}
        for index, atom in enumerate(graph.atoms):
            if (type(atom) is not Atom or type(atom.index) is not int or atom.index != index
                    or type(atom.unit) is not str or atom.unit not in positions
                    or type(atom.name) is not str or not atom.name
                    or atom.unit_template not in self.layout.residue_codes):
                raise DataValidationError('source atom identity/index/unit/template mismatch')
            position = positions[atom.unit]
            if position in codes and codes[position] != atom.unit_template:
                raise DataValidationError('source unit has mixed template identities')
            codes[position] = atom.unit_template
            key = (position, atom.name)
            if key in source_by_key:
                raise DataValidationError('duplicate source atom in a unit')
            source_by_key[key] = index
        if set(codes) != set(range(len(unit_order))):
            raise DataValidationError('unit_order must cover every source unit exactly')
        source_bonds, peptide_edges, ss_edges = {}, set(), []
        for bond in graph.bonds:
            if (type(bond) is not Bond or type(bond.first) is not int or type(bond.second) is not int
                    or not 0 <= bond.first < len(graph.atoms) or not 0 <= bond.second < len(graph.atoms)
                    or bond.first == bond.second or isinstance(bond.order, bool)
                    or not isinstance(bond.order, Real) or bond.order not in (1., 1.5, 2., 3.)
                    or type(bond.source) is not str or not bond.source.strip()
                    or bond.origin_kind not in ('template', 'connection')):
                raise DataValidationError('source bond requires explicit valid endpoints/order/provenance')
            first, second = graph.atoms[bond.first], graph.atoms[bond.second]
            first_key, second_key = (positions[first.unit], first.name), (positions[second.unit], second.name)
            key = tuple(sorted((first_key, second_key)))
            if key in source_bonds:
                raise DataValidationError('duplicate source bond')
            source_bonds[key] = (float(bond.order), bond.origin_kind)
            if bond.origin_kind == 'template':
                if first.unit != second.unit:
                    raise DataValidationError('cross-unit bond cannot have template origin')
                continue
            if bond.order != 1.:
                raise DataValidationError('reaction/backbone connections must be single bonds')
            if {first.name, second.name} == {'N', 'C'}:
                carbon, nitrogen = (first, second) if first.name == 'C' else (second, first)
                peptide_edges.add((positions[carbon.unit], positions[nitrogen.unit]))
            elif (first.name == second.name == 'SG' and first.unit_template == second.unit_template == 'CYS'
                  and first.unit != second.unit):
                ss_edges.append(tuple(sorted((positions[first.unit], positions[second.unit]))))
            else:
                raise DataValidationError('unsupported connection: expected explicit peptide or CYS SS bond')
        chain = {(i, i + 1) for i in range(len(unit_order) - 1)}
        if peptide_edges == chain | {(len(unit_order) - 1, 0)} and not ss_edges:
            closure = ('HT', -1, -1)
        elif peptide_edges == chain and len(ss_edges) == 1:
            closure = ('SS',) + ss_edges[0]
        else:
            raise DataValidationError('source is not exactly one declared HT/SS macrocycle in N-to-C order')
        tokens = (tuple(self.layout.residue_codes.index(codes[i]) for i in range(len(unit_order)))
                  + (self.layout.pad_token,) * (self.layout.max_residues - len(unit_order))
                  + (self.layout.closure_choices.index(closure),))
        decoded = self.decode_endpoint(tokens)
        expected_keys, decoded_slots = {}, {}
        for atom, slot in zip(decoded.graph.atoms, decoded.slot_indices):
            residue = slot // len(self.atom_keys)
            key = (residue, atom.name)
            expected_keys[key] = atom
            decoded_slots[key] = slot
        if set(source_by_key) != set(expected_keys):
            raise DataValidationError('source heavy atoms differ from decoder (missing atom/OXT or extra atom)')
        for key, source_index in source_by_key.items():
            source, expected = graph.atoms[source_index], expected_keys[key]
            if (type(source.formal_charge) is not int
                    or (source.element, source.formal_charge, source.stereochemistry,
                        source.unit_stereochemistry, source.unit_template)
                    != (expected.element, expected.formal_charge, expected.stereochemistry,
                        expected.unit_stereochemistry, expected.unit_template)):
                raise DataValidationError('source atom metadata does not exactly match decoder')
        expected_bonds = {}
        for bond in decoded.graph.bonds:
            left, right = decoded.graph.atoms[bond.first], decoded.graph.atoms[bond.second]
            left_key = (decoded.slot_indices[bond.first] // len(self.atom_keys), left.name)
            right_key = (decoded.slot_indices[bond.second] // len(self.atom_keys), right.name)
            expected_bonds[tuple(sorted((left_key, right_key)))] = (bond.order, bond.origin_kind)
        if source_bonds != expected_bonds:
            raise DataValidationError('source bonds/order/origin do not exactly match decoder')
        slots = tuple(decoded_slots[positions[atom.unit], atom.name] for atom in graph.atoms)
        return tokens, slots

    def graph_to_tokens(self, graph: AtomGraph, *, unit_order: tuple[str, ...]) -> tuple[int, ...]:
        """Bind all atom/bond identities using caller-declared, bond-verified N-to-C order.

        Source names and provenance strings are preserved outside this codec;
        bond ``source`` must be explicit but need not equal the decoder's recipe
        string.  Endpoints, orders and template/connection origin match exactly.
        No order, bonds, missing atoms or closures are inferred from coordinates.
        """
        return self._encode_graph(graph, unit_order)[0]

    def bind_endpoint(self, complex: ChemicalComplex, *, unit_order: tuple[str, ...]) -> BoundJointEndpoint:
        if type(complex) is not ChemicalComplex or complex.endpoint.graph != complex.graph:
            raise DataValidationError('ChemicalComplex with coordinates bound to its exact graph required')
        return self.bind_graph_endpoint(complex.graph, complex.endpoint.coordinates,
                                        unit_order=unit_order, coordinate_unit=complex.coordinate_unit,
                                        coordinate_frame=complex.coordinate_frame)

    def bind_graph_endpoint(self, graph: AtomGraph, coordinates: tuple[tuple[float, float, float], ...], *,
                            unit_order: tuple[str, ...], coordinate_unit: str,
                            coordinate_frame: str) -> BoundJointEndpoint:
        """Bind an explicitly built observed graph without unrelated target/stereo objects."""
        tokens, slots = self._encode_graph(graph, unit_order)
        if type(coordinates) is not tuple or len(coordinates) != len(slots):
            raise DataValidationError('source endpoint requires every observed heavy-atom coordinate')
        for point in coordinates:
            _point(point, 'source endpoint')
        if (coordinate_unit != 'angstrom' or type(coordinate_frame) is not str
                or not coordinate_frame.strip()):
            raise DataValidationError('explicit angstrom coordinate unit and nonempty frame required')
        points = dict(zip(slots, coordinates))
        current = self.current_chemistry(tokens)
        for tetra, sign in zip(current.tetrahedra, current.signs):
            if _direction([points[slot] for slot in tetra]) != sign:
                raise DataValidationError('endpoint stereo contradicts independent CCD ideal geometry')
        return BoundJointEndpoint(tokens, slots, coordinates, coordinate_unit, coordinate_frame)


def build_explicit_joint_catalog(library: ReferenceLibrary, *, residue_codes: tuple[str, ...],
                                 min_residues: int, max_residues: int) -> JointCatalog:
    """Compile an explicit standard-AA subset (including small synthetic tests).

    A caller supplying synthetic ReferenceLibrary data has only synthetic test
    evidence.  This compiler does not download, authenticate or certify CCD.
    """
    if type(library) is not ReferenceLibrary:
        raise DataValidationError('loaded ReferenceLibrary required; use existing load_reference_library')
    _sha(library.manifest_sha256, 'reference manifest digest')
    if (type(residue_codes) is not tuple or not residue_codes
            or any(code not in STANDARD_RESIDUE_CODES for code in residue_codes)
            or len(set(residue_codes)) != len(residue_codes)):
        raise DataValidationError('explicit unique tuple of standard amino-acid codes required')
    templates = []
    for code in residue_codes:
        reference = library.templates.get(code)
        if reference is None or reference.code != code:
            raise DataValidationError(f'missing or mismatched required reference template {code}')
        adjacency = _validated_reference(reference)
        atoms = tuple(sorted(reference.atoms, key=lambda atom: atom.name))
        bonds = tuple(sorted((ReferenceBond(*sorted((bond.first, bond.second)), float(bond.order),
                                           bond.raw_order, bond.aromatic) for bond in reference.bonds),
                             key=lambda bond: (bond.first, bond.second)))
        points = {atom.name: atom.ideal for atom in atoms}
        tetrahedra = []
        for atom in atoms:
            if atom.stereo in ('R', 'S'):
                neighbors = tuple(sorted(adjacency[atom.name]))
                if len(neighbors) not in (3, 4):
                    raise DataValidationError(f'{code}.{atom.name}: stereo needs 3/4 heavy neighbors')
                tetrahedra.append((atom.name,) + neighbors[:3])
        tetrahedra = tuple(tetrahedra)
        signs = tuple(_direction([points[name] for name in tetra]) for tetra in tetrahedra)
        ports = (('N', 'N'), ('C', 'C')) + ((('SG', 'SG'),) if code == 'CYS' else ())
        templates.append(JointTemplate(code, reference.sha256, reference.component_type,
                                       atoms, bonds, ports, tetrahedra, signs))
    templates = tuple(templates)
    digest = _digest(_catalog_payload(templates, library.manifest_sha256, RECIPE_VERSION, CATALOG_SCOPE))
    keys = tuple((template.code, atom.name) for template in templates for atom in template.atoms)
    layout = JointLayout(max_residues=max_residues, min_residues=min_residues,
                         residue_codes=residue_codes, atom_keys=keys, catalog_sha256=digest)
    return JointCatalog(layout, templates, library.manifest_sha256)


def build_joint_catalog(library: ReferenceLibrary, *, min_residues: int, max_residues: int) -> JointCatalog:
    """Production V1: exactly the 20 standard residues, never implicit D/caps."""
    return build_explicit_joint_catalog(library, residue_codes=STANDARD_RESIDUE_CODES,
                                        min_residues=min_residues, max_residues=max_residues)
