"""Synthetic parser/identity fixtures, not experimental structure evidence."""
from dataclasses import replace
import hashlib
import unittest
from test_joint_loading import synthetic_library, synthetic_sample
from cyclopeptide.data.joint_catalog import build_explicit_joint_catalog
from cyclopeptide.data.joint_sources import parse_source, bind_source, training_record, target_values, SourceRejected, pack_atom_mapping, unpack_atom_mapping


def source_row(raw,fmt='mmcif',split='test'):
    return dict(source_id='fixture:one',parent_id='parent:one',split=split,
        source=dict(path='fixture.cif' if fmt=='mmcif' else 'fixture.pdb',sha256=hashlib.sha256(raw).hexdigest(),
                    format=fmt,dataset='synthetic',license='synthetic-test-only',origin='synthetic tests'),
        model=1,ligand_chain='L',receptor_chains=['R','S'],excluded_polymer_chains={},
        nonpolymer_policy='exclude-and-report',accept_polymer_backbone=True,homology_group=None,scope={})


def cif_fixture(*,closure='HT',codes=('ALA','CYS','GLY'),alt=False,missing=None,mirror=False,
                external=False,ligand_shift=0.,reverse_auth=False,receptor_codes=('ALA','GLY')):
    lib=synthetic_library();s=synthetic_sample(lib,codes,closure=closure,explicit_backbone=False)
    lines=['data_fixture','#']
    def loop(tags,rows):
        lines.append('loop_');lines.extend(tags)
        lines.extend(' '.join(str(x) for x in row) for row in rows);lines.append('#')
    loop(['_entity_poly.entity_id','_entity_poly.type'],[(1,'polypeptide(L)'),(2,'polypeptide(L)'),(3,'polypeptide(L)')])
    loop(['_struct_asym.id','_struct_asym.entity_id'],[('L',1),('R',2),('S',3),('W',4)])
    loop(['_entity_poly_seq.entity_id','_entity_poly_seq.num','_entity_poly_seq.mon_id'],
         [(1,i+1,c) for i,c in enumerate(codes)]+[(2,1,receptor_codes[0]),(3,1,receptor_codes[1])])
    names=['group_PDB','id','type_symbol','label_atom_id','label_alt_id','label_comp_id','label_asym_id','label_entity_id','label_seq_id',
           'Cartn_x','Cartn_y','Cartn_z','occupancy','auth_seq_id','auth_comp_id','auth_asym_id','auth_atom_id','pdbx_PDB_ins_code','pdbx_PDB_model_num']
    ar=[]
    for a in s.peptide.atoms:
        if missing==(a.residue.number,a.name):continue
        x,y,z=a.coordinates
        ar.append(['ATOM','lig-'+str(a.serial),a.element,a.name,'A' if alt and a.serial==1 else '.',a.residue.name,'L',1,a.residue.number,
                   x+ligand_shift,y,-z if mirror else z,1.,a.residue.number+99,a.residue.name,'B',a.name,'?',1])
    ar += [['ATOM','target-one','C','CA','.',receptor_codes[0],'R',2,1,100.,0.,0.,1.,40,receptor_codes[0],'A','CA','?',1],
           ['ATOM','target-two','O','O','.',receptor_codes[1],'S',3,1,200.,0.,0.,1.,80,receptor_codes[1],'C','O','?',1],
           ['HETATM','water','O','O','.','HOH','W',4,'.',0.,0.,0.,1.,99,'HOH','A','O','?',1]]
    loop(['_atom_site.'+n for n in names],ar)
    ct=['id','conn_type_id','ptnr1_label_asym_id','ptnr1_label_seq_id','ptnr1_label_comp_id','ptnr1_label_atom_id','ptnr1_symmetry',
        'ptnr2_label_asym_id','ptnr2_label_seq_id','ptnr2_label_comp_id','ptnr2_label_atom_id','ptnr2_symmetry','pdbx_value_order']
    conn=[]
    if closure=='HT':conn=[['c1','covale','L',len(codes),codes[-1],'C','1_555','L',1,codes[0],'N','1_555','SING']]
    elif closure=='SS':conn=[['s1','disulf','L',1,codes[0],'SG','1_555','L',len(codes),codes[-1],'SG','1_555','SING']]
    if external:conn.append(['bad','covale','L',1,codes[0],'N','1_555','W','.','HOH','O','1_555','SING'])
    if conn:loop(['_struct_conn.'+n for n in ct],conn)
    return ('\n'.join(lines)+'\n').encode()


def pdb_fixture(closure='HT',codes=('ALA','CYS','GLY'),seqres=True):
    s=synthetic_sample(synthetic_library(),codes,closure=closure,explicit_backbone=False)
    lines=[]
    if seqres:lines.append('SEQRES   1 L %4d  '%len(codes)+' '.join(codes))
    atoms=list(s.peptide.atoms)+[s.receptor.atoms[0]]
    rr=replace(s.receptor.atoms[0].residue,chain='S',name='GLY')
    atoms.append(replace(s.receptor.atoms[0],serial=10004,residue=rr,coordinates=(200.,0.,0.)))
    for a in atoms:
        r=a.residue;x,y,z=a.coordinates
        lines.append(f'ATOM  {a.serial:5d} {a.name:>4s} {r.name:3s} {r.chain:1s}{r.number:4d}    {x:8.3f}{y:8.3f}{z:8.3f}{1.:6.2f}{10.:6.2f}          {a.element:>2s}')
    for c in s.connections:lines.append(f'CONECT{c.first_serial:5d}{c.second_serial:5d}')
    lines.append('END')
    return ('\n'.join(lines)+'\n').encode()


class SourceTests(unittest.TestCase):
    def setUp(self):
        self.library=synthetic_library()
        self.catalog=build_explicit_joint_catalog(self.library,residue_codes=('ALA','CYS','GLY'),min_residues=2,max_residues=4)

    def bind(self,raw,row=None):
        row=row or source_row(raw)
        return bind_source(parse_source(raw,row),row,self.catalog,observation_ref=dict(path='source-observation.json',sha256='a'*64))

    def test_cif_native_evidence_auth_label_and_atom_id(self):
        raw=cif_fixture();r=source_row(raw);obs=parse_source(raw,r);v=self.bind(raw,r)
        self.assertEqual(v['provenance']['source_split'],'test')
        self.assertEqual(v['interface_mask'],(True,True))
        self.assertEqual(v['target_coordinates'],((100.,0.,0.),(200.,0.,0.)))
        evidence=obs.metadata(r)['connection_evidence']
        self.assertEqual(evidence[0]['record']['id'],'c1')
        self.assertTrue(any(c.source=='struct_conn:covale' for c in obs.sample.connections))
        self.assertFalse(any(c.source=='LINK' for c in obs.sample.connections))
        m=next(m for m in obs.atom_mapping if m['atom_id']=='lig-1')
        self.assertEqual((m['label_asym_id'],m['auth_asym_id'],m['auth_seq_id']),('L','B','100'))
        self.assertEqual(obs.scope['omitted_nonpolymer'],{'HOH':1})
        self.assertEqual(len(obs.target_atoms),2)
        self.assertNotIn('pdb_sha256',v['provenance'])
        with self.assertRaisesRegex(ValueError,'heldout'):training_record(v,self.catalog)

    def test_train_and_val_records_are_valid(self):
        raw=cif_fixture()
        for split in ('train','val'):
            r=source_row(raw,split=split);v=self.bind(raw,r)
            self.assertEqual(training_record(v,self.catalog).provenance['source_split'],split)

    def test_ss_has_observed_terminal_oxt(self):
        raw=cif_fixture(closure='SS',codes=('CYS','ALA','CYS'))
        v=self.bind(raw);self.assertEqual(v['provenance']['closure'],['SS',0,2])
        raw=cif_fixture(closure='SS',codes=('CYS','ALA','CYS'),missing=(3,'OXT'))
        with self.assertRaisesRegex(ValueError,'missing atom/OXT'):self.bind(raw)

    def test_linear_is_not_cyclized(self):
        raw=cif_fixture(closure=None)
        with self.assertRaisesRegex(ValueError,'exactly one'):self.bind(raw)

    def test_missing_sidechain_and_reflected_stereo_rejected(self):
        for raw in (cif_fixture(missing=(1,'CB')),cif_fixture(mirror=True)):
            with self.assertRaises(ValueError):self.bind(raw)

    def test_altloc_and_external_links_fail_closed(self):
        for raw in (cif_fixture(alt=True),cif_fixture(external=True)):
            with self.assertRaises(SourceRejected):self.bind(raw)

    def test_target_unchanged_by_ligand_geometry_and_quality(self):
        results=[]
        for raw in (cif_fixture(),cif_fixture(ligand_shift=999.),cif_fixture(mirror=True),cif_fixture(alt=True),cif_fixture(missing=(1,'CB'))):
            obs=parse_source(raw,source_row(raw),target_only=True);t,c=target_values(obs)
            results.append((t['target_coordinates'],t['target_elements'],t['interface_mask']))
            self.assertNotIn('tokens',t);self.assertNotIn('coordinates',t)
            self.assertEqual(c['model_to_full_rows'],[0,1])
            self.assertEqual(set(c),{'schema','target_sha256','coordinate_unit','coordinate_frame','atoms','model_to_full_rows','scope'})
        self.assertTrue(all(v==results[0] for v in results))

    def test_complete_role_partition_required(self):
        raw=cif_fixture();r=source_row(raw);r['receptor_chains']=['R']
        with self.assertRaisesRegex(ValueError,'roles must cover'):parse_source(raw,r)
        r['excluded_polymer_chains']={'S':'explicit non-receptor protein'}
        self.assertEqual(len(parse_source(raw,r,target_only=True).target_atoms),1)
        r['excluded_polymer_chains']['R']='duplicate'
        with self.assertRaisesRegex(ValueError,'overlap'):parse_source(raw,r)

    def test_original_hash_mismatch_is_fatal_not_candidate_reject(self):
        raw=cif_fixture();r=source_row(raw);r['source']['sha256']='0'*64
        with self.assertRaises(RuntimeError):parse_source(raw,r)

    def test_missing_polymer_residue_and_unknown_residue(self):
        raw=cif_fixture().replace(b'1 2 CYS',b'1 2 DAL')
        with self.assertRaisesRegex(ValueError,'entity_poly_seq'):self.bind(raw)

    def test_symmetry_and_bond_order_rejected(self):
        for raw in (cif_fixture().replace(b'1_555',b'2_555'),cif_fixture().replace(b'SING',b'DOUB')):
            with self.assertRaises(ValueError):self.bind(raw)

    def test_pdb_multichain_conect_and_seqres(self):
        raw=pdb_fixture();r=source_row(raw,'pdb');v=self.bind(raw,r)
        self.assertEqual(v['interface_mask'],(True,True))
        self.assertEqual(parse_source(raw,r).connection_evidence[0]['kind'],'CONECT')
        bad=pdb_fixture(seqres=False)
        with self.assertRaisesRegex(ValueError,'SEQRES'):self.bind(bad,source_row(bad,'pdb'))

    def test_model_and_nonpolymer_scope(self):
        raw=cif_fixture();r=source_row(raw);r['model']=2
        with self.assertRaisesRegex(ValueError,'no observed atoms'):parse_source(raw,r)

    def test_receptor_external_covalent_scope_without_endpoint_relaxation(self):
        raw=cif_fixture().replace(b'c1 covale L 3 GLY C 1_555 L 1 ALA N 1_555 SING',
            b'c1 covale L 3 GLY C 1_555 L 1 ALA N 1_555 SING\nglycan covale R 1 ALA CA 1_555 W . HOH O 1_555 SING')
        r=source_row(raw)
        with self.assertRaisesRegex(SourceRejected,'covalent appendage'):parse_source(raw,r,target_only=True)
        with self.assertRaisesRegex(ValueError,'excluded chain'):self.bind(raw,r)

    def test_unknown_covalent_type_and_missing_field_fail_per_candidate(self):
        raw=cif_fixture().replace(b'c1 covale',b'c1 novel-crosslink')
        with self.assertRaisesRegex(SourceRejected,'unknown selected'):self.bind(raw)
        raw=cif_fixture().replace(b'_atom_site.auth_seq_id',b'_atom_site.unsupported_field')
        with self.assertRaisesRegex(SourceRejected,'required field'):self.bind(raw)

    def test_model_receptor_altloc_not_silently_chosen(self):
        raw=cif_fixture().replace(b'target-one C CA .',b'target-one C CA A')
        with self.assertRaisesRegex(SourceRejected,'altloc'):parse_source(raw,source_row(raw),target_only=True)

    def test_factored_mapping_roundtrip_all_raw_fields(self):
        for raw,fmt in ((cif_fixture(),'mmcif'),(pdb_fixture(),'pdb')):
            obs=parse_source(raw,source_row(raw,fmt))
            packed=pack_atom_mapping(obs.atom_mapping)
            self.assertEqual(packed['schema'],'joint-source-atom-map-v1')
            self.assertEqual(unpack_atom_mapping(packed),list(obs.atom_mapping))
            self.assertEqual(len(packed['atoms']),len(obs.atom_mapping))
            self.assertLess(len(packed['residues']),len(packed['atoms']))

    def test_pdb_target_only_still_checks_external_covalent_records(self):
        raw=pdb_fixture()+b'CONECT10001    1\n'
        with self.assertRaisesRegex(SourceRejected,'explicit connectivity'):parse_source(raw,source_row(raw,'pdb'),target_only=True)

    def test_pdb_seqres_count_serial_and_receptor_identity_are_validated(self):
        base=pdb_fixture()
        cases=[base.replace(b'SEQRES   1 L    3',b'SEQRES   1 L   30'),
               base.replace(b'SEQRES   1 L    3',b'SEQRES   2 L    3'),
               b'SEQRES   1 R    1  CYS\n'+base]
        for raw in cases:
            for target_only in (True,False):
                with self.subTest(raw=raw[:50],target_only=target_only):
                    with self.assertRaisesRegex(SourceRejected,'SEQRES'):
                        parse_source(raw,source_row(raw,'pdb'),target_only=target_only)

    def test_pdb_receptor_natural_missing_sequence_is_allowed_and_scoped(self):
        base=pdb_fixture();raw=b'SEQRES   1 R    3  CYS ALA ARG\n'+base
        obs=parse_source(raw,source_row(raw,'pdb'),target_only=True)
        seq=obs.sequences[0]
        self.assertEqual(seq['residue_codes'],['CYS','ALA','ARG'])
        self.assertEqual(seq['observed_residue_codes'],['ALA'])
        self.assertIn('subsequence',seq['sequence_scope'])
        self.assertEqual(seq['observed_sequence_sha256'],hashlib.sha256(b'ALA').hexdigest())
        obs=parse_source(base,source_row(base,'pdb'),target_only=True)
        self.assertIn('full sequence not validated',obs.sequences[0]['sequence_scope'])

    def test_cif_auth_residue_chain_and_atom_mapping_consistency(self):
        base=cif_fixture();lines=base.decode().splitlines()
        index=next(i for i,x in enumerate(lines) if x.startswith('ATOM lig-2 '))
        for field,value in ((13,'777'),(15,'Z'),(17,'A'),(16,'N')):
            changed=list(lines);parts=changed[index].split();parts[field]=value;changed[index]=' '.join(parts)
            raw=('\n'.join(changed)+'\n').encode()
            with self.assertRaisesRegex(SourceRejected,'author'):parse_source(raw,source_row(raw))

    def test_cif_struct_conn_author_insertion_model_and_atom_claims(self):
        base=cif_fixture()
        for tag,value in (('pdbx_ptnr1_PDB_ins_code','A'),('pdbx_ptnr1_PDB_model_num','2'),('ptnr1_auth_atom_id','N')):
            raw=base.replace(b'_struct_conn.pdbx_value_order\n',('_struct_conn.pdbx_value_order\n_struct_conn.'+tag+'\n').encode())
            raw=raw.replace(b'1_555 SING\n',('1_555 SING '+value+'\n').encode())
            with self.assertRaisesRegex(SourceRejected,'mismatch'):parse_source(raw,source_row(raw))

    def test_receptor_unknown_or_unsupported_connection_types_fail_closed(self):
        base=cif_fixture();anchor=b'c1 covale L 3 GLY C 1_555 L 1 ALA N 1_555 SING'
        for kind in ('covale_sugar','covale_base','covale_phosphate','modres','unrecognized-link','COVALE_SUGAR','.'):
            for partner in ('W . HOH O','S 1 GLY O'):
                extra=('guard '+kind+' R 1 ALA CA 1_555 '+partner+' 1_555 SING').encode()
                raw=base.replace(anchor,anchor+b'\n'+extra)
                for target_only in (False,True):
                    with self.subTest(kind=kind,partner=partner,target_only=target_only):
                        with self.assertRaisesRegex(SourceRejected,'unknown selected'):
                            parse_source(raw,source_row(raw),target_only=target_only)

    def test_receptor_supported_covalent_external_links_are_case_insensitive(self):
        base=cif_fixture();anchor=b'c1 covale L 3 GLY C 1_555 L 1 ALA N 1_555 SING'
        for kind in ('covale','COVALE','CoVaLe','disulf','DISULF'):
            extra=('guard '+kind+' R 1 ALA CA 1_555 W . HOH O 1_555 SING').encode()
            raw=base.replace(anchor,anchor+b'\n'+extra)
            with self.assertRaisesRegex(SourceRejected,'covalent appendage'):
                parse_source(raw,source_row(raw),target_only=True)
            with self.assertRaisesRegex(SourceRejected,'excluded chain'):
                self.bind(raw)

    def test_known_noncovalent_external_records_are_case_insensitive(self):
        base=cif_fixture();anchor=b'c1 covale L 3 GLY C 1_555 L 1 ALA N 1_555 SING'
        for kind in ('metalc','hydrog','saltbr','METALC','HYDROG','SALTBR'):
            extra=('guard '+kind+' R 1 ALA CA 1_555 W . HOH O 1_555 SING').encode()
            raw=base.replace(anchor,anchor+b'\n'+extra)
            self.assertEqual(len(parse_source(raw,source_row(raw),target_only=True).target_atoms),2)
            self.assertEqual(self.bind(raw)['target_coordinates'],self.bind(base)['target_coordinates'])

    def test_uppercase_ligand_closure_preserves_native_raw_evidence(self):
        for raw in (cif_fixture().replace(b'c1 covale',b'c1 COVALE'),
                    cif_fixture(closure='SS',codes=('CYS','ALA','CYS')).replace(b's1 disulf',b's1 DISULF')):
            obs=parse_source(raw,source_row(raw));self.bind(raw)
            self.assertTrue(obs.connection_evidence[0]['record']['conn_type_id'].isupper())
            self.assertTrue(obs.sample.connections[0].source in ('struct_conn:covale','struct_conn:disulf'))

    def test_ligand_only_unknown_connection_does_not_change_target_only_scope(self):
        raw=cif_fixture().replace(b'c1 covale',b'c1 unrecognized-link')
        self.assertEqual(len(parse_source(raw,source_row(raw),target_only=True).target_atoms),2)
        with self.assertRaisesRegex(SourceRejected,'unknown selected'):self.bind(raw)

    def test_receptor_sequences_follow_label_roles(self):
        raw=cif_fixture();obs=parse_source(raw,source_row(raw),target_only=True)
        self.assertEqual([(s['chain'],s['residue_codes']) for s in obs.sequences],[('R',['ALA']),('S',['GLY'])])
        self.assertEqual(obs.sequences[0]['exact_sequence_sha256'],hashlib.sha256(b'ALA').hexdigest())


if __name__=='__main__':unittest.main()
