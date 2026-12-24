"""Bounded observed sources. No archive, distance bonds, coordinate repair or training.

CIF uses label identities for binding and preserves author/entity/atom identifiers
in a separate lossless mapping. PDB keeps its actual LINK/SSBOND/CONECT evidence.
The target-only path does not inspect ligand geometry or closure quality.
"""
from __future__ import annotations
from collections import Counter
from dataclasses import asdict, dataclass
import hashlib
import math

from .records import AtomRecord, CovalentConnection, DataValidationError, ParsedChain, ParsedComplex, ResidueIdentity
from .joint_catalog import STANDARD_RESIDUE_CODES
from .joint_loading import bind_joint_observation, JointTrainingRecord, validate_joint_training_record, _check_chain, _json_values
from .pdb import _connections

HYDROGEN = frozenset(('H', 'D', 'T'))
NONCOVALENT_CONNECTIONS = frozenset(('metalc', 'hydrog', 'saltbr'))
SUPPORTED_COVALENT_CONNECTIONS = frozenset(('covale', 'disulf'))


class SourceRejected(DataValidationError):
    """Expected per-candidate chemical/structural rejection, not an I/O error."""


def reject(message):
    raise SourceRejected(message)


def _connection_kind(conn):
    # ucode is case-insensitive. Preserve the original value in raw evidence.
    kind=conn.get('conn_type_id','').casefold()
    if kind not in NONCOVALENT_CONNECTIONS | SUPPORTED_COVALENT_CONNECTIONS:
        reject('unsupported/unknown selected struct_conn type: '+kind)
    return kind


def _number(value, label, integer=False):
    try:
        result = int(value) if integer else float(value)
    except (ValueError, TypeError, OverflowError) as e:
        raise SourceRejected('invalid ' + label) from e
    if not math.isfinite(result):
        reject('nonfinite ' + label)
    return result


def _chain(name, atoms, breaks=()):
    atoms = tuple(atoms)
    if not atoms:
        reject('configured chain has no observed atoms: ' + name)
    residues = tuple(dict.fromkeys(a.residue for a in atoms))
    identities = [(r.number, r.insertion_code) for r in residues]
    if len(set(identities)) != len(identities):
        reject('ambiguous residue identity: ' + name)
    names = [(a.residue, a.name) for a in atoms]
    if len(set(names)) != len(names) or any(a.altloc for a in atoms):
        reject('ambiguous/nonblank altloc or duplicate atom: ' + name)
    if any(a.occupancy is not None and not 0 < a.occupancy <= 1 for a in atoms):
        reject('nonpositive/invalid occupancy: ' + name)
    chain=ParsedChain(name, atoms, residues, tuple(residues.index(a.residue) for a in atoms), tuple(breaks))
    try:_check_chain(chain,'source chain')
    except DataValidationError as e:raise SourceRejected(str(e)) from e
    return chain


def _roles(row, polymer_chains, protein_chains):
    ligand = row['ligand_chain']; receptors = row['receptor_chains']; excluded = row['excluded_polymer_chains']
    selected = [ligand] + receptors + list(excluded)
    if len(set(selected)) != len(selected):
        reject('chain roles overlap')
    if set(selected) != set(polymer_chains):
        reject('roles must cover all source polymer chains, including explicitly excluded chains')
    if not set([ligand] + receptors) <= set(protein_chains):
        reject('selected ligand/receptor must be source-declared protein polymers')


def pack_atom_mapping(rows):
    """Lossless row factoring; no atom/identifier is dropped or inferred.

    atoms rows begin with a residue-table index followed by atom_fields values.
    residue_fields/residues retain every other original key, including auth vs
    label, entity, model, insertion code and record type. PDB line is per-atom.
    """
    rows=list(rows)
    if not rows:return dict(schema='joint-source-atom-map-v1',residue_fields=[],atom_fields=[],residues=[],atoms=[])
    keys=tuple(rows[0])
    if any(set(r)!=set(keys) for r in rows):raise RuntimeError('inconsistent source mapping keys')
    per_atom={'source_atom_row','atom_id','label_atom_id','auth_atom_id','altloc','occupancy','line'}
    atom_fields=[k for k in keys if k in per_atom];residue_fields=[k for k in keys if k not in per_atom]
    residues=[];indices={};atoms=[]
    for row in rows:
        key=tuple(row[k] for k in residue_fields)
        if key not in indices:indices[key]=len(residues);residues.append(list(key))
        atoms.append([indices[key]]+[row[k] for k in atom_fields])
    value=dict(schema='joint-source-atom-map-v1',residue_fields=residue_fields,atom_fields=atom_fields,residues=residues,atoms=atoms)
    if unpack_atom_mapping(value)!=rows:raise RuntimeError('source mapping factoring changed original identity')
    return value


def unpack_atom_mapping(value):
    if type(value) is not dict or set(value)!={'schema','residue_fields','atom_fields','residues','atoms'} or value['schema']!='joint-source-atom-map-v1':
        raise ValueError('invalid factored atom map schema')
    rf,af=value['residue_fields'],value['atom_fields']
    if type(rf) is not list or type(af) is not list or len(set(rf+af))!=len(rf+af):raise ValueError('invalid atom map fields')
    out=[]
    for row in value['atoms']:
        if type(row) is not list or len(row)!=len(af)+1 or type(row[0]) is not int or not 0<=row[0]<len(value['residues']):raise ValueError('invalid factored atom row')
        residue=value['residues'][row[0]]
        if type(residue) is not list or len(residue)!=len(rf):raise ValueError('invalid factored residue row')
        out.append(dict(zip(rf,residue))|dict(zip(af,row[1:])))
    return out


@dataclass(frozen=True)
class ObservedSource:
    sample: ParsedComplex | None
    receptors: tuple[ParsedChain, ...]
    atom_mapping: tuple[dict, ...]
    connection_evidence: tuple[dict, ...]
    sequences: tuple[dict, ...]
    scope: dict
    source_format: str
    sha256: str
    model: int

    @property
    def target_atoms(self):
        return tuple(a for c in self.receptors for a in c.atoms if a.element not in HYDROGEN)

    def metadata(self, row):
        return dict(source=dict(row['source']), source_id=row['source_id'], parent_id=row['parent_id'],
                    original_split=row['split'], atom_mapping=pack_atom_mapping(self.atom_mapping),
                    connection_evidence=list(self.connection_evidence), receptor_sequences=list(self.sequences),
                    scope=self.scope, caller_scope=row['scope'], source_format=self.source_format)


def _sequence(chain, sequence, identities, *, observed_sequence=None, declaration="source-polymer-sequence"):
    codes = list(sequence)
    # Full declaration is preferred over observed-only rows; missing target
    # sidechains do not change target sequence identity or the selected region.
    digest = hashlib.sha256('-'.join(codes).encode()).hexdigest()
    return dict(chain=chain, residue_codes=codes, exact_sequence_sha256=digest,
                standard_residues_only=all(c in STANDARD_RESIDUE_CODES for c in codes),
                observed_residue_codes=list(observed_sequence if observed_sequence is not None else codes),
                observed_sequence_sha256=hashlib.sha256("-".join(observed_sequence if observed_sequence is not None else codes).encode()).hexdigest(),
                sequence_scope=declaration, residue_identities=identities)


def _scope(row, fmt, omitted, polymer, atom_count):
    return dict(source_format=fmt, source_sha256=row['source']['sha256'], model=row['model'],
                receptor_chains=list(row['receptor_chains']),
                excluded_polymer_chains=dict(row['excluded_polymer_chains']),
                source_polymer_chains=sorted(polymer), nonpolymer_policy='exclude-and-report',
                omitted_nonpolymer=omitted, receptor_heavy_atoms=atom_count,
                assembly='source-coordinate-model-only; no biological/symmetry expansion',
                collision_scope='selected-receptor-protein-heavy-only; not full environment',
                interface_policy='all-receptor-heavy-atoms', ligand_contact_selection=False)


def _cif(raw, row, target_only, max_atoms):
    import gemmi  # An unavailable parser is infrastructure failure, not rejected chemistry.
    try:
        block = gemmi.cif.read_string(raw.decode('utf8')).sole_block()
    except (UnicodeError, ValueError, RuntimeError) as e:
        raise SourceRejected('invalid single-block mmCIF') from e

    def table(category):
        t = block.find_mmcif_category(category)
        tags = [str(x).split('.', 1)[1] for x in t.tags]
        return [{k: gemmi.cif.as_string(str(v)) for k, v in zip(tags, record)} for record in t]

    poly = {x['entity_id']: x['type'] for x in table('_entity_poly.')}
    asym = {x['id']: x['entity_id'] for x in table('_struct_asym.')}
    polymer = {c for c, e in asym.items() if e in poly}
    protein = {c for c in polymer if poly[asym[c]] in ('polypeptide(L)', 'polypeptide(D)')}
    _roles(row, polymer, protein)
    selected = set(row['receptor_chains']) | (set() if target_only else {row['ligand_chain']})
    for c in selected:
        if poly[asym[c]] != 'polypeptide(L)':
            reject('selected protein is not declared polypeptide(L): ' + c)
    rows = table('_atom_site.')
    if len(rows) > max_atoms:
        reject('source atom row limit exceeded')
    seqs = {}
    for x in table('_entity_poly_seq.'):
        if x['entity_id'] not in poly:
            continue
        n = _number(x['num'], 'entity sequence number', True)
        seq = seqs.setdefault(x['entity_id'], {})
        if n in seq:
            reject('ambiguous entity polymer sequence')
        seq[n] = x['mon_id']
    observed, maps, all_atom_ids, lookup, omissions = {}, [], set(), {}, Counter()
    label_auth,auth_label,label_chain_auth,auth_chain_label,author_atoms={},{},{},{},set()
    for i, a in enumerate(rows, 1):
        model = _number(a.get('pdbx_PDB_model_num', '1'), 'model number', True)
        if model != row['model']:
            continue
        chain = a['label_asym_id']
        if chain not in polymer:
            omissions[a.get('label_comp_id', '?')] += 1
        if chain not in selected:
            continue
        if a['id'] in all_atom_ids:
            reject('duplicate source atom_site.id')
        all_atom_ids.add(a['id'])
        if a['label_entity_id'] != asym[chain]:
            reject('atom entity disagrees with struct_asym')
        n = _number(a['label_seq_id'], 'label_seq_id', True)
        if seqs.get(asym[chain], {}).get(n) != a['label_comp_id']:
            reject('atom residue differs from entity_poly_seq')
        if a.get('auth_comp_id', a['label_comp_id']) != a['label_comp_id']:
            reject('label/auth component disagreement')
        label_residue=(chain,n,a['label_comp_id'])
        author_residue=(a['auth_asym_id'],a['auth_seq_id'],a.get('auth_comp_id',a['label_comp_id']),a.get('pdbx_PDB_ins_code',''))
        if not all(author_residue[:3]):reject('missing author residue identity')
        if label_auth.setdefault(label_residue,author_residue)!=author_residue or auth_label.setdefault(author_residue,label_residue)!=label_residue:
            reject('label/author residue mapping is inconsistent or non-bijective')
        if label_chain_auth.setdefault(chain,author_residue[0])!=author_residue[0] or auth_chain_label.setdefault(author_residue[0],chain)!=chain:
            reject('label/author polymer chain mapping is inconsistent or non-bijective')
        author_atom=author_residue+(a.get('auth_atom_id',a['label_atom_id']),)
        if author_atom in author_atoms:reject('duplicate author atom identity/altloc')
        author_atoms.add(author_atom)
        name = a['label_atom_id']; element = a['type_symbol'].upper()
        xyz = tuple(_number(a[x], x) for x in ('Cartn_x', 'Cartn_y', 'Cartn_z'))
        alt = a.get('label_alt_id', '')
        occupancy = _number(a['occupancy'], 'occupancy')
        residue = ResidueIdentity(chain, n, '', a['label_comp_id'], a['group_PDB'])
        atom = AtomRecord(i, name, element, False, residue, xyz, alt, occupancy)
        observed.setdefault(chain, []).append(atom)
        key = (chain, str(n), a['label_comp_id'], name)
        if key in lookup:
            reject('ambiguous altloc/duplicate CIF atom')
        lookup[key] = atom
        maps.append(dict(source_atom_row=i, atom_id=a['id'], label_asym_id=chain,
                         auth_asym_id=a['auth_asym_id'], label_entity_id=a['label_entity_id'],
                         label_seq_id=a['label_seq_id'], auth_seq_id=a['auth_seq_id'],
                         insertion_code=a.get('pdbx_PDB_ins_code', ''), label_comp_id=a['label_comp_id'],
                         auth_comp_id=a.get('auth_comp_id', a['label_comp_id']),
                         label_atom_id=name, auth_atom_id=a.get('auth_atom_id', name),
                         model=model, altloc=alt, occupancy=occupancy, group_PDB=a['group_PDB']))
    chains = {c: _chain(c, observed.get(c, [])) for c in selected}
    sequence_info = []
    for c in row['receptor_chains']:
        seq = seqs.get(asym[c], {})
        if not seq or sorted(seq) != list(range(1, max(seq) + 1)):
            reject('receptor declared sequence incomplete/ambiguous')
        identity = []
        seen_residues=set()
        for m in maps:
            if m['label_asym_id']!=c or m['label_seq_id'] in seen_residues:continue
            seen_residues.add(m['label_seq_id'])
            identity.append({k:m[k] for k in ('label_asym_id','auth_asym_id','label_entity_id','label_seq_id',
                'auth_seq_id','insertion_code','label_comp_id','auth_comp_id','model')})
        sequence_info.append(_sequence(c, [seq[n] for n in sorted(seq)], identity,
            observed_sequence=[r.name for r in chains[c].residues],declaration="mmCIF-entity_poly_seq; observed residues label-bound"))
    connections, evidence = [], []
    external_receptor_links=[]
    conn_rows=table('_struct_conn.')
    receptor_set=set(row['receptor_chains'])
    for conn in conn_rows:
        labels=[conn.get('ptnr%d_label_asym_id'%j) for j in (1,2)]
        if not any(c in receptor_set for c in labels):
            continue
        kind=_connection_kind(conn)
        if kind in NONCOVALENT_CONNECTIONS:
            continue
        if any(c not in receptor_set for c in labels):
            external_receptor_links.append(dict(record_id=conn.get('id',''),connection_type=conn.get('conn_type_id'),
                endpoint_label_chains=labels,endpoint_comp_ids=[conn.get('ptnr%d_label_comp_id'%j,'') for j in (1,2)],
                endpoint_atom_names=[conn.get('ptnr%d_label_atom_id'%j,'') for j in (1,2)]))
    if target_only and external_receptor_links:
        reject('selected receptor has explicit covalent appendage/chain outside receptor scope')
    if not target_only:
        ligand = chains[row['ligand_chain']]; seq = seqs.get(asym[ligand.chain_id], {})
        if sorted(seq) != list(range(1, len(seq) + 1)) or tuple(r.number for r in ligand.residues) != tuple(sorted(seq)):
            reject('missing/reordered ligand polymer residues')
        for conn in conn_rows:
            labels = [conn.get('ptnr%d_label_asym_id' % j) for j in (1, 2)]
            if not any(c in selected for c in labels):
                continue
            kind = _connection_kind(conn)
            if kind in NONCOVALENT_CONNECTIONS:
                continue  # Known noncovalent categories do not create source edges.
            if any(c not in selected for c in labels):
                reject('covalent connection to excluded chain/entity')
            endpoints = []
            for j in (1, 2):
                if conn.get('ptnr%d_symmetry' % j, '') not in ('', '1_555'):
                    reject('nonidentity symmetry connection unsupported')
                if conn.get('pdbx_ptnr%d_label_alt_id' % j, ''):
                    reject('alternate conformer connection unsupported')
                key = tuple(conn.get('ptnr%d_label_%s' % (j, k), '') for k in ('asym_id', 'seq_id', 'comp_id', 'atom_id'))
                atom = lookup.get(key)
                if atom is None:
                    reject('dangling/unobserved struct_conn endpoint')
                auth = next(m for m in maps if m['source_atom_row'] == atom.serial)
                for k in ('asym_id', 'seq_id', 'comp_id'):
                    claim = conn.get('ptnr%d_auth_%s' % (j, k), '')
                    if claim and claim != auth['auth_' + k]:
                        reject('struct_conn label/auth mismatch')
                insertion=conn.get('pdbx_ptnr%d_PDB_ins_code'%j,'')
                if insertion and insertion!=auth['insertion_code']:
                    reject('struct_conn author insertion code mismatch')
                model_claim=conn.get('pdbx_ptnr%d_PDB_model_num'%j,'')
                if model_claim and _number(model_claim,'connection model',True)!=row['model']:
                    reject('struct_conn model mismatch')
                atom_claim=conn.get('ptnr%d_auth_atom_id'%j,'')
                if atom_claim and atom_claim!=auth['auth_atom_id']:
                    reject('struct_conn author atom mismatch')
                endpoints.append(atom.serial)
            order = conn.get('pdbx_value_order', '').upper()
            if order not in ('', 'SING', 'DOUB', 'TRIP'):
                reject('unsupported explicit struct_conn bond order')
            connection = CovalentConnection(*endpoints, 'struct_conn:' + kind,
                                            {'SING': 1, 'DOUB': 2, 'TRIP': 3}.get(order))
            connections.append(connection); evidence.append(dict(record=conn, resolved_atom_rows=endpoints))
        sample = ParsedComplex(row['source_id'], row['source']['dataset'], row['split'],
            row['source']['path'], chains[row['receptor_chains'][0]], ligand, None, row['model'], '',
            row['source']['sha256'], connections=tuple(connections))
    else:
        sample = None
    receptors = tuple(chains[c] for c in row['receptor_chains'])
    scope = _scope(row, 'mmcif', dict(omissions), polymer,
                   sum(a.element not in HYDROGEN for c in receptors for a in c.atoms))
    scope['excluded_receptor_covalent_connections']=external_receptor_links
    scope['receptor_completeness']=('protein-component-only; covalent appendage excluded' if external_receptor_links
                                   else 'selected-observed-protein-heavy-only; missing atoms not completed')
    scope['complete_receptor_chemistry_validated']=False
    return ObservedSource(sample, receptors, tuple(maps), tuple(evidence), tuple(sequence_info),
                          scope, 'mmcif', row['source']['sha256'], row['model'])


def _pdb(raw, row, target_only, max_atoms):
    try:
        lines = raw.decode('ascii').splitlines()
    except UnicodeError as e:
        raise SourceRejected('PDB must be ASCII') from e
    model, in_model, explicit, before_model = 1, False, False, False
    atoms, maps, raw_serials, raw_names, links, seqres = [], [], {}, {}, [], {}
    seqres_declarations={}
    polymer, omissions, breaks, last = set(), Counter(), {}, {}
    count = 0
    selected = set(row['receptor_chains']) | (set() if target_only else {row['ligand_chain']})
    for lineno, line in enumerate(lines, 1):
        if len(line) > 1024:
            reject('PDB line too long')
        record = line[:6].strip()
        if record == 'SEQRES':
            if len(line)<20:reject('truncated SEQRES')
            c=line[11:12];serial=_number(line[7:10],'SEQRES serial',True);total=_number(line[13:17],'SEQRES numRes',True)
            monomers=line[19:70].split()
            if not c.strip() or total<1 or serial<1 or not 1<=len(monomers)<=13:reject('invalid SEQRES declaration')
            seqres_declarations.setdefault(c,[]).append((serial,total,len(monomers)))
            seqres.setdefault(c, []).extend(monomers); continue
        if record == 'MODEL':
            if before_model:
                reject('mixed implicit and explicit PDB models')
            explicit = in_model = True; model = _number(line[10:14], 'MODEL', True); continue
        if record == 'ENDMDL':
            in_model = False; continue
        active = (not explicit and row['model'] == 1) or (in_model and model == row['model'])
        if record in ('LINK', 'CONECT', 'SSBOND'):
            if not in_model or active:
                links.append((record, line, lineno))
            continue
        if record == 'TER' and active:
            c = line[21:22]
            if c in last: breaks.setdefault(c, []).append(last[c])
        if record not in ('ATOM', 'HETATM') or not active:
            continue
        if not explicit: before_model = True
        count += 1
        if count > max_atoms or len(line) < 78:
            reject('source atom limit/truncated PDB explicit element')
        c, resname = line[21:22], line[17:20].strip()
        is_polymer = record == 'ATOM' or resname in STANDARD_RESIDUE_CODES
        if is_polymer: polymer.add(c)
        else: omissions[resname] += 1
        serial = _number(line[6:11], 'PDB serial', True)
        raw_serials.setdefault(serial, []).append(c if is_polymer else '@nonpolymer:' + c)
        if c not in selected or not is_polymer:
            continue
        name, alt = line[12:16].strip(), line[16].strip()
        residue = ResidueIdentity(c, _number(line[22:26], 'residue', True), line[26].strip(), resname, record)
        element = line[76:78].strip().upper()
        if not element: reject('explicit PDB element is required')
        xyz = tuple(_number(line[a:b], 'PDB coordinate') for a, b in ((30,38),(38,46),(46,54)))
        occ = _number(line[54:60], 'PDB occupancy')
        atom = AtomRecord(serial, name, element, False, residue, xyz, alt, occ)
        atoms.append(atom); last[c] = residue
        raw_names.setdefault((c,residue.number,residue.insertion_code,resname,name), []).append(alt)
        maps.append(dict(source_atom_row=serial, atom_id=str(serial), auth_asym_id=c,
            auth_seq_id=str(residue.number), insertion_code=residue.insertion_code, auth_comp_id=resname,
            auth_atom_id=name, model=row['model'], altloc=alt, occupancy=occ, group_PDB=record, line=lineno))
    for c,declared in seqres_declarations.items():
        total=declared[0][1]
        if (any(x[1]!=total for x in declared) or [x[0] for x in declared]!=list(range(1,len(declared)+1))
                or len(seqres[c])!=total or any(x[2]!=13 for x in declared[:-1])):
            reject('inconsistent/truncated SEQRES numRes or serial sequence')
    polymer.update(seqres)
    _roles(row, polymer, polymer)
    if len({a.serial for a in atoms}) != len(atoms): reject('duplicate PDB atom serial')
    chains = {c: _chain(c, [a for a in atoms if a.residue.chain==c], breaks.get(c, [])) for c in selected}
    sequences = []
    for c in row['receptor_chains']:
        observed_codes=[r.name for r in chains[c].residues]
        if c in seqres:
            declared=iter(seqres[c])
            if any(not any(code==candidate for candidate in declared) for code in observed_codes):
                reject('PDB receptor observed sequence contradicts SEQRES order/content')
        sequences.append(_sequence(c,seqres.get(c,observed_codes),
            [m for m in maps if m['auth_asym_id']==c],observed_sequence=observed_codes,
            declaration=('PDB-SEQRES; observed residues ordered-subsequence-validated' if c in seqres
                         else 'PDB-observed-residues-only; full sequence not validated')))
    sequences=tuple(sequences)
    if not target_only:
        ligand = chains[row['ligand_chain']]
        if seqres.get(ligand.chain_id) != [r.name for r in ligand.residues]:
            reject('PDB ligand requires complete matching SEQRES; no terminal/residue completion inferred')
        try:
            connections = _connections(links, tuple(atoms), raw_serials, raw_names, selected)
        except DataValidationError as e:
            raise SourceRejected(str(e)) from e
        sample = ParsedComplex(row['source_id'],row['source']['dataset'],row['split'],row['source']['path'],
            chains[row['receptor_chains'][0]],ligand,None,row['model'],'',row['source']['sha256'],connections=connections)
    else:
        try:_connections(links,tuple(atoms),raw_serials,raw_names,selected)
        except DataValidationError as e:raise SourceRejected('selected receptor explicit connectivity: '+str(e)) from e
        sample = None
    receptors = tuple(chains[c] for c in row['receptor_chains'])
    return ObservedSource(sample,receptors,tuple(maps),tuple(dict(kind=k,line=n,text=t) for k,t,n in links),
        sequences,_scope(row,'pdb',dict(omissions),polymer,sum(a.element not in HYDROGEN for c in receptors for a in c.atoms)),
        'pdb',row['source']['sha256'],row['model'])


def parse_source(raw, row, *, target_only=False, max_bytes=5_000_000, max_atoms=100000):
    if type(raw) is not bytes or not raw or len(raw)>max_bytes:
        reject('source outside byte budget')
    if hashlib.sha256(raw).hexdigest()!=row['source']['sha256']:
        # Byte mismatch is an integrity/infrastructure failure: never count as bad chemistry.
        raise RuntimeError('source SHA256 differs from frozen manifest')
    try:
        return (_cif if row['source']['format']=='mmcif' else _pdb)(raw,row,target_only,max_atoms)
    except (KeyError,IndexError) as e:
        raise SourceRejected('source missing/invalid required field: '+str(e)) from e


def bind_source(observed, row, catalog, *, observation_ref=None):
    if observed.sample is None: reject('target-only observation has no endpoint')
    metadata=dict(source=dict(row['source']),source_id=row['source_id'],parent_id=row['parent_id'],
                  original_split=row['split'],source_format=observed.source_format,model=observed.model,
                  scope=observed.scope,caller_scope=row['scope'])
    try:_json_values(metadata)
    except DataValidationError as e:raise RuntimeError('source provenance metadata budget/structure failed: '+str(e)) from e
    try:
        values=bind_joint_observation(observed.sample,catalog,source_id=row['source_id'],parent_id=row['parent_id'],
            unit_order=observed.sample.peptide.residues,
            interface_serials=tuple(a.serial for a in observed.target_atoms),
            accept_polymer_backbone=row['accept_polymer_backbone'],receptor_chains=observed.receptors,
            source_format=observed.source_format,observation_metadata=metadata)
    except DataValidationError as e:
        raise SourceRejected(str(e)) from e
    if observation_ref is not None:
        values['provenance']['source_observation_ref']=dict(observation_ref)
    return values


def training_record(values, catalog):
    if values['provenance']['source_split'] not in ('train','val'):
        reject('heldout observations cannot become training records')
    if 'source_observation_ref' not in values['provenance']:reject('training requires hash-bound source observation sidecar')
    try:_json_values(values['provenance'])
    except DataValidationError as e:raise RuntimeError('training provenance metadata budget failed: '+str(e)) from e
    record=JointTrainingRecord(**values)
    validate_joint_training_record(record,catalog=catalog)
    return record


def target_values(observed):
    from .chiral_loading import fixed_vocabularies
    vocab=fixed_vocabularies(); atoms=observed.target_atoms
    try:
        elements=[vocab['target_elements'][a.element] for a in atoms]
        residues=[vocab['target_residues'][a.residue.name] for a in atoms]
    except KeyError as e:
        raise SourceRejected('unknown target category: '+str(e)) from e
    if not atoms: reject('empty receptor heavy atoms')
    target=dict(schema='joint-target-v1',target_coordinates=[list(a.coordinates) for a in atoms],
        target_elements=elements,target_residues=residues,interface_mask=[True]*len(atoms),
        target_encoding=dict(target_elements=vocab['target_elements'],target_residues=vocab['target_residues'],coordinate_unit='angstrom'),
        coordinate_unit='angstrom',coordinate_frame=('observed-PDB:sha256:' if observed.source_format=='pdb' else 'observed-mmcif:sha256:')+observed.sha256)
    context=dict(schema='joint-denovo-target-context-v1',target_sha256='',coordinate_unit='angstrom',
        coordinate_frame=target['coordinate_frame'],atoms=[dict(row_id='model:%s:source-row:%s'%(observed.model,a.serial),
        element=a.element,coordinates=list(a.coordinates)) for a in atoms],model_to_full_rows=list(range(len(atoms))),scope=observed.scope)
    return target,context
