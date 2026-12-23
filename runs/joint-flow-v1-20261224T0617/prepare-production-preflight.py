"""Build synthetic endpoint records against the real 20-AA CCD catalog.

Only input preparation for a zero-optimizer CLI preflight. These coordinates are
translated CCD ideal templates, NOT an observed cyclic peptide or admitted data.
Length 2 is a deliberately tiny engineering fixture, not a scientific bound.
"""
from hashlib import sha256
import json
from pathlib import Path

from cyclopeptide.data.chemical_bridge import load_reference_library
from cyclopeptide.data.chiral_loading import fixed_vocabularies
from cyclopeptide.data.joint_catalog import build_joint_catalog
from cyclopeptide.data.joint_loading import JointTrainingRecord, record_to_json, validate_joint_training_record

root = Path('runs/joint-flow-v1-20261224T0617/production-preflight-input')
root.mkdir(exist_ok=False)
library = load_reference_library('data/raw/ccd-bridge-20261224')
catalog = build_joint_catalog(library, min_residues=2, max_residues=2)
assert len(catalog.templates) == 20
vocab = fixed_vocabularies()
encoding = {key: vocab[key] for key in ('target_elements', 'target_residues')}
encoding['coordinate_unit'] = 'angstrom'
templates = {item.code: item for item in catalog.templates}
rows = []
for split, pair in (('train', ('ALA', 'CYS')), ('val', ('THR', 'ILE'))):
    tokens = tuple(catalog.layout.residue_codes.index(name) for name in pair) + (0,)
    decoded = catalog.decode_endpoint(tokens)
    coordinates = []
    for atom, slot in zip(decoded.graph.atoms, decoded.slot_indices):
        ideal = next(row.ideal for row in templates[atom.unit_template].atoms if row.name == atom.name)
        position = slot // len(catalog.layout.atom_keys)
        coordinates.append((ideal[0] + 4 * position, ideal[1], ideal[2]))
    record = JointTrainingRecord(
        source_id='synthetic-ccd-' + split, parent_id='synthetic-parent-' + split,
        layout_fingerprint=catalog.layout.fingerprint(), tokens=tokens,
        slot_indices=decoded.slot_indices, coordinates=tuple(coordinates),
        target_coordinates=((0., 0., 5.), (1., 1., 6.)),
        target_elements=(vocab['target_elements']['C'], vocab['target_elements']['N']),
        target_residues=(vocab['target_residues']['ALA'], vocab['target_residues']['GLY']),
        interface_mask=(True, True),
        provenance={'synthetic': True, 'source_split': split, 'coordinate_unit': 'angstrom',
                    'coordinate_frame': 'synthetic-CCD-test-frame', 'target_encoding': encoding,
                    'scope': 'translated CCD ideals; not observed complex or chemical admission'})
    validate_joint_training_record(record, catalog=catalog)
    body = record_to_json(record).encode('utf8')
    path = root / (split + '.json')
    path.write_bytes(body)
    rows.append(dict(source_id=record.source_id, parent_id=record.parent_id, split=split,
                     path=path.name, sha256=sha256(body).hexdigest()))
# Deliberately absent test file demonstrates full metadata audit without body I/O.
rows.append(dict(source_id='synthetic-test-no-body', parent_id='synthetic-parent-test',
                 split='test', path='absent-test.json', sha256='0' * 64))
(root / 'manifest.json').write_text(json.dumps(dict(schema='joint-training-manifest-v1', records=rows),
                                            indent=2, allow_nan=False), encoding='utf8')
print(json.dumps(dict(scope='synthetic inputs using real CCD; zero optimizer preparation',
                      templates=len(catalog.templates), atom_slots=catalog.layout.num_atom_slots,
                      layout=catalog.layout.fingerprint(), output=str(root))))
