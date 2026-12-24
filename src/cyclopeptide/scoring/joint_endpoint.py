"""Independent, explicitly parameterized diagnostics of decoded joint endpoints.

No relaxation, repair, energy, affinity, source authentication or experimental
acceptance is implemented. Scientific thresholds have NO defaults. Stereo signs
come from frozen CCD ideals, never generated coordinates. Full target means only
the supplied selected receptor heavy atoms, not an entire biological environment.
"""
from dataclasses import asdict
import math

from ..chemistry.rdkit_validation import validate_atom_graph
from ..chemistry.subgraph import Edge, Endpoint, Unit, UnitGraph
from ..chemistry.topology import analyze_topology
from ..flow.stereo_condition import StereoCenterDeclaration, StereoCondition
from ..flow.typed_target import TypedTarget
from .full_target_clash import RowRadius, diagnose_full_target_clashes
from .stereo_endpoint import DIRECTION_SEMANTICS, diagnose_stereo_endpoint


AXES = ('graph', 'closure', 'stereo', 'full_target_clash')
POLICY_SCHEMA = 'joint-denovo-policy-v1'


def exact(value, keys, name):
    if type(value) is not dict or set(value) != set(keys):
        raise ValueError(f'{name}: missing or unknown fields')


def finite(value, name, *, positive=False, nonnegative=False):
    if type(value) not in (int, float):
        raise ValueError(f'{name}: finite real required')
    try:
        value = float(value)
    except OverflowError:
        raise ValueError(f'{name}: finite real required') from None
    if not math.isfinite(value) or (positive and value <= 0) or (nonnegative and value < 0):
        raise ValueError(f'{name}: invalid finite real')
    return value


def text(value, name):
    if type(value) is not str or not value.strip():
        raise ValueError(f'{name}: nonblank string required')


def _interval(value, name, low, high):
    if type(value) is not list or len(value) != 2:
        raise ValueError(f'{name}: [lower, upper] required')
    a, b = (finite(x, name) for x in value)
    if not low <= a <= b <= high:
        raise ValueError(f'{name}: invalid ordered interval')


def validate_policy(policy, *, catalog_sha256=None, target_elements=()):
    """Validate a complete explicit policy, not its scientific calibration."""
    exact(policy, ('schema', 'label', 'closure', 'stereo', 'clash'), 'policy')
    if policy['schema'] != POLICY_SCHEMA:
        raise ValueError('unsupported policy schema')
    text(policy['label'], 'policy label')
    closure = policy['closure']
    exact(closure, ('HT', 'SS', 'length_epsilon', 'cross_epsilon'), 'closure policy')
    finite(closure['length_epsilon'], 'closure length_epsilon', positive=True)
    finite(closure['cross_epsilon'], 'closure cross_epsilon', positive=True)
    for kind in ('HT', 'SS'):
        rule = closure[kind]
        exact(rule, ('distance', 'angles', 'dihedrals'), kind)
        _interval(rule['distance'], 'distance', 0, 1e6)
        if rule['distance'][0] <= 0:
            raise ValueError('closure distance lower bound must be positive')
        if type(rule['angles']) is not list or len(rule['angles']) != 2:
            raise ValueError('exactly two closure angle intervals required')
        for interval in rule['angles']:
            _interval(interval, 'angle degrees', 0, 180)
        if type(rule['dihedrals']) is not list or not 1 <= len(rule['dihedrals']) <= 16:
            raise ValueError('one to sixteen explicit dihedral intervals required')
        for interval in rule['dihedrals']:
            _interval(interval, 'dihedral degrees', -180, 180)
    stereo = policy['stereo']
    exact(stereo, ('length_threshold', 'area_threshold', 'relative_volume_threshold',
                   'reference_review'), 'stereo policy')
    for name in ('length_threshold', 'area_threshold', 'relative_volume_threshold'):
        finite(stereo[name], name, positive=True)
    review = stereo['reference_review']
    exact(review, ('catalog_sha256', 'status', 'evidence'), 'reference review')
    digest = review['catalog_sha256']
    if (type(digest) is not str or len(digest) != 64 or
            any(c not in '0123456789abcdef' for c in digest)):
        raise ValueError('review requires catalog SHA256')
    if catalog_sha256 is not None and digest != catalog_sha256:
        raise ValueError('review catalog SHA256 mismatch')
    if review['status'] not in ('verified', 'unreviewed'):
        raise ValueError('invalid reference review status')
    if review['status'] == 'verified':
        text(review['evidence'], 'review evidence')
    elif review['evidence'] is not None:
        text(review['evidence'], 'review evidence')
    clash = policy['clash']
    exact(clash, ('radii', 'radii_source', 'tolerance', 'comparison', 'max_clashes'), 'clash policy')
    if type(clash['radii']) is not dict or not clash['radii']:
        raise ValueError('explicit element radius table required')
    for element, radius in clash['radii'].items():
        text(element, 'radius element')
        finite(radius, 'radius', positive=True)
    required = set(target_elements) | {'C', 'N', 'O', 'S'}
    if not required <= set(clash['radii']):
        raise ValueError('radius table does not cover target and V1 candidate elements')
    text(clash['radii_source'], 'radii_source')
    finite(clash['tolerance'], 'clash tolerance', nonnegative=True)
    if clash['comparison'] not in ('lt', 'le'):
        raise ValueError('clash comparison must be lt or le')
    if type(clash['max_clashes']) is not int or clash['max_clashes'] < 0:
        raise ValueError('explicit nonnegative max_clashes required')
    if any(clash['radii'][a] + clash['radii'][b] <= clash['tolerance']
           for a in required for b in ('C', 'N', 'O', 'S')):
        raise ValueError('radius sum minus tolerance must be positive')
    return policy


def _sub(a, b):
    return tuple(x-y for x, y in zip(a, b))


def _dot(a, b):
    return math.fsum(x*y for x, y in zip(a, b))


def _cross(a, b):
    return (a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0])


def _unit(a, epsilon):
    length = math.hypot(*a)
    if not math.isfinite(length) or length <= epsilon:
        return None
    return tuple(x/length for x in a)


def _angle(a, b, c, epsilon):
    u, v = _unit(_sub(a, b), epsilon), _unit(_sub(c, b), epsilon)
    if u is None or v is None:
        return None
    return math.degrees(math.acos(max(-1., min(1., _dot(u, v)))))


def _dihedral(a, b, c, d, length_epsilon, cross_epsilon):
    # Signed atan2 convention, [-180,180], on a-b-c-d in that order.
    middle = _unit(_sub(c, b), length_epsilon)
    left, right = _unit(_sub(a, b), length_epsilon), _unit(_sub(d, c), length_epsilon)
    if middle is None or left is None or right is None:
        return None
    v = tuple(x-_dot(left, middle)*y for x, y in zip(left, middle))
    w = tuple(x-_dot(right, middle)*y for x, y in zip(right, middle))
    v, w = _unit(v, cross_epsilon), _unit(w, cross_epsilon)
    if v is None or w is None:
        return None
    return math.degrees(math.atan2(_dot(_cross(middle, v), w), _dot(v, w)))


def _within(value, intervals, *, periodic=False):
    if value is None:
        return None
    possibilities = (value, value-360, value+360) if periodic else (value,)
    return any(lo <= item <= hi for item in possibilities for lo, hi in intervals)


def diagnose_closure_geometry(graph, coordinates, closure, residue_count, policy):
    """Closure bond + two angles + signed torsion; not whole-conformer validation."""
    kind, first, second = closure
    lookup = {(atom.unit, atom.name): atom.index for atom in graph.atoms}
    if kind == 'HT':
        keys = ((f'residue:{residue_count-1}', 'CA'), (f'residue:{residue_count-1}', 'C'),
                ('residue:0', 'N'), ('residue:0', 'CA'))
    elif kind == 'SS':
        keys = ((f'residue:{first}', 'CB'), (f'residue:{first}', 'SG'),
                (f'residue:{second}', 'SG'), (f'residue:{second}', 'CB'))
    else:
        raise ValueError('unsupported closure kind')
    if any(key not in lookup for key in keys):
        return dict(status='unknown', reason='missing_closure_atoms')
    indices = tuple(lookup[key] for key in keys)
    edge = frozenset(indices[1:3])
    if not any(frozenset((b.first, b.second)) == edge and b.order == 1 for b in graph.bonds):
        return dict(status='failed', reason='closure_single_bond_missing')
    points = [coordinates[i] for i in indices]
    epsilon = policy['length_epsilon']
    distance = finite(math.dist(points[1], points[2]), 'closure distance', nonnegative=True)
    angles = [_angle(*points[:3], epsilon), _angle(*points[1:], epsilon)]
    torsion = _dihedral(*points, epsilon, policy['cross_epsilon'])
    rule = policy[kind]
    checks = [_within(distance, [rule['distance']])]
    checks += [_within(value, [interval]) for value, interval in zip(angles, rule['angles'])]
    checks += [_within(torsion, rule['dihedrals'], periodic=True)]
    status = 'failed' if False in checks else 'unknown' if None in checks else 'passed'
    return dict(status=status, reason='explicit_closure_thresholds', kind=kind,
                atom_indices=list(indices), atom_ids=[f'{unit}/{name}' for unit, name in keys],
                distance=distance, angles_degrees=angles, dihedral_degrees=torsion,
                checks=checks, thresholds=rule, length_epsilon=epsilon,
                cross_epsilon=policy['cross_epsilon'], comparison='inclusive',
                dihedral_convention='atan2(dot(cross(bc,v),w),dot(v,w)); a-b-c-d',
                limitation='closure local geometry only; no bond-wide, intra-clash or energy check')


def _graph_axis(graph):
    result = validate_atom_graph(graph)
    unavailable = any(issue.code == 'rdkit_unavailable' for issue in result.errors)
    units = tuple(dict.fromkeys(atom.unit for atom in graph.atoms))
    by_unit = {unit: [atom for atom in graph.atoms if atom.unit == unit] for unit in units}
    unit_records = tuple(Unit(unit, by_unit[unit][0].unit_template, '',
                              tuple(atom.name for atom in by_unit[unit])) for unit in units)
    edges = []
    for bond in graph.bonds:
        if bond.origin_kind != 'connection':
            continue
        a, b = graph.atoms[bond.first], graph.atoms[bond.second]
        edges.append(Edge(Endpoint(a.unit, a.name), Endpoint(b.unit, b.name), bond.source))
    topology = analyze_topology(UnitGraph(unit_records, tuple(edges)))
    if topology.cycle_rank != 1 or not topology.connected:
        status, reason = 'failed', 'unit_graph_not_one_connected_cycle'
    elif not topology.has_peptide_cycle:
        status, reason = 'unsupported', 'conservative_inter_unit_macrocycle_not_established'
    elif unavailable:
        status, reason = 'unavailable', 'rdkit_unavailable'
    else:
        status, reason = ('passed', 'sanitized_and_unit_topology') if result.valid else ('failed', 'rdkit_rejected')
    return dict(status=status, reason=reason, errors=[asdict(x) for x in result.errors],
                warnings=[asdict(x) for x in result.warnings], topology=asdict(topology),
                limitation='RDKit implicit-H valence/aromaticity and explicit inter-unit topology only')


def _stereo_axis(graph, coordinates, tokens, slots, catalog, policy, unit, frame):
    chemistry = catalog.current_chemistry(tokens)
    if not chemistry.tetrahedra:
        return dict(status='not_applicable', reason='no_catalog_declared_centers', centers=[])
    review = policy['reference_review']
    if review['status'] != 'verified':
        return dict(status='unavailable', reason='independent_reference_unreviewed')
    inverse = {slot: i for i, slot in enumerate(slots)}
    declarations = []
    for tetra, sign in zip(chemistry.tetrahedra, chemistry.signs):
        center, *neighbors = [inverse[i] for i in tetra]
        declarations.append(StereoCenterDeclaration(center, tuple(neighbors), sign,
            DIRECTION_SEMANTICS, 'CCD-independent-ideal:' + catalog.layout.catalog_sha256,
            'verified', review['evidence']))
    stereo = StereoCondition(len(graph.atoms), 'catalog:' + catalog.layout.catalog_sha256,
                             'decoded graph rows; inverse slot_indices mapping', tuple(declarations))
    result = diagnose_stereo_endpoint(coordinates, graph=graph, reviewed_graph=graph,
        stereo=stereo, required_center_indices=tuple(row.center for row in declarations),
        length_threshold=policy['length_threshold'], area_threshold=policy['area_threshold'],
        relative_volume_threshold=policy['relative_volume_threshold'],
        coordinate_unit=unit, coordinate_frame=frame,
        reviewed_coordinate_unit=unit, reviewed_coordinate_frame=frame)
    value = asdict(result)
    value['diagnostic_status'] = value['status']
    value['status'] = {'match': 'passed', 'mismatch': 'failed', 'unknown': 'unknown',
                       'not_applicable': 'not_applicable'}[result.status]
    value['reason'] = 'catalog_ordered_direction_comparison_not_CIP_certification'
    return value


def _clash_axis(graph, coordinates, context, policy, unit, frame):
    atoms = context['atoms']
    target = TypedTarget(coordinates=tuple(tuple(a['coordinates']) for a in atoms),
        coordinate_unit=context['coordinate_unit'], coordinate_frame=context['coordinate_frame'],
        elements=tuple(a['element'] for a in atoms), residue_types=('declared-receptor',)*len(atoms),
        interface_mask=(True,)*len(atoms), interface_source='user-declared',
        atom_ids=tuple(a['row_id'] for a in atoms), residue_ids=None, main_side_chain=None,
        bonds=None, formal_charges=None, aromatic=None,
        hydrogen_bond_donor=None, hydrogen_bond_acceptor=None)
    candidate_ids = tuple(f'{a.unit}/{a.name}' for a in graph.atoms)
    result = diagnose_full_target_clashes(target, coordinates,
        target_row_ids=target.atom_ids, candidate_row_ids=candidate_ids,
        candidate_coordinate_unit=unit, candidate_coordinate_frame=frame,
        target_radii=tuple(RowRadius(a['row_id'], policy['radii'][a['element']]) for a in atoms),
        candidate_radii=tuple(RowRadius(i, policy['radii'][a.element])
                              for i, a in zip(candidate_ids, graph.atoms)),
        tolerance=policy['tolerance'], comparison=policy['comparison'])
    return dict(status='passed' if len(result.clashes) <= policy['max_clashes'] else 'failed',
                reason='all_supplied_receptor_heavy_atom_pairs', max_clashes=policy['max_clashes'],
                clash_count=len(result.clashes), radii_source=policy['radii_source'],
                evidence=asdict(result), scope=context['scope'])


def diagnose_joint_endpoint(sample, catalog, target_context, policy):
    """Rebind raw/decoded artifacts, then run all four axes without short-circuiting.

    Malformed/tampered sample contracts raise. Numeric diagnostic failures are
    unknown with a reason, not silent zero/pass. Unexpected environment errors
    propagate to the runner, which preserves raw artifacts and aborts the run.
    """
    validate_policy(policy, catalog_sha256=catalog.layout.catalog_sha256,
                    target_elements=[a['element'] for a in target_context['atoms']])
    if sample['status'] != 'decoded-unvalidated':
        raise ValueError('diagnostics require a decoded sample')
    raw = sample['raw']
    tokens = tuple(raw['tokens'])
    decoded = catalog.decode_endpoint(tokens)
    expected_graph = asdict(decoded.graph)
    # JSON normalizes tuples to lists; compare through that representation.
    import json
    if (sample['graph'] != json.loads(json.dumps(expected_graph)) or
            sample['slot_indices'] != list(decoded.slot_indices) or
            sample['residue_codes'] != list(decoded.residue_codes) or
            sample['closure'] != list(decoded.closure)):
        raise ValueError('decoded sample identity differs from frozen catalog')
    if raw['final_time'] != 1 or type(raw['x']) is not list or len(raw['x']) != catalog.layout.num_atom_slots:
        raise ValueError('sample is incomplete or all-slot coordinates mismatch')
    rows = []
    for point in raw['x']:
        if type(point) is not list or len(point) != 3:
            raise ValueError('sample coordinates require xyz rows')
        rows.append(tuple(finite(x, 'sample coordinate') for x in point))
    coordinates = tuple(rows[i] for i in decoded.slot_indices)
    if sample['atom_coordinates'] != [list(row) for row in coordinates]:
        raise ValueError('real atom coordinates differ from raw slot binding')
    unit, frame = sample['coordinate_unit'], sample['coordinate_frame']
    if unit != target_context['coordinate_unit'] or frame != target_context['coordinate_frame']:
        raise ValueError('sample and target diagnostic frame/unit mismatch')
    functions = {
        'graph': lambda: _graph_axis(decoded.graph),
        'closure': lambda: diagnose_closure_geometry(decoded.graph, coordinates, decoded.closure,
                                                     len(decoded.residue_codes), policy['closure']),
        'stereo': lambda: _stereo_axis(decoded.graph, coordinates, tokens, decoded.slot_indices,
                                      catalog, policy['stereo'], unit, frame),
        'full_target_clash': lambda: _clash_axis(decoded.graph, coordinates, target_context,
                                                policy['clash'], unit, frame),
    }
    axes = {}
    for name, function in functions.items():
        try:
            axes[name] = function()
        except (ValueError, OverflowError, ZeroDivisionError) as error:
            axes[name] = dict(status='unknown', reason='diagnostic_computation_error',
                              error_type=type(error).__name__, error=str(error))
    states = [row['status'] for row in axes.values()]
    passed = False if 'failed' in states else True if all(s in ('passed', 'not_applicable') for s in states) else None
    return dict(schema='joint-denovo-diagnostics-v1', axes=axes, qualification_pass=passed,
                scope='four declared diagnostics only; not complete chemical/physical validity',
                unassessed=['whole_graph_bond_geometry', 'intramolecular_clashes', 'energy', 'affinity',
                            'experimental_activity', 'synthesis_feasibility'], repaired=False)
