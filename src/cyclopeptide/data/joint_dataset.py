"""Source-manifest preparation, auditable denominators and heldout separation.

No optimizer/model import. File/hash/config failures abort; chemical failures
remain individual audit rows. A caller's homology declaration is not an
independent validation or a claim of unseen protein families.
"""
from __future__ import annotations
from collections import Counter
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import stat
import time

from .joint_loading import _json_values, record_to_dict
from .joint_catalog import build_joint_catalog
from .joint_sources import SourceRejected, parse_source, bind_source, training_record, target_values, pack_atom_mapping

SOURCE_SCHEMA='joint-denovo-source-manifest-v1'
INTERFACE='all-receptor-heavy-atoms'
ROW_FIELDS={'source_id','parent_id','split','source','model','ligand_chain','receptor_chains',
            'excluded_polymer_chains','nonpolymer_policy','accept_polymer_backbone','homology_group','scope'}


def canonical_bytes(value):
    return (json.dumps(value,sort_keys=True,indent=2,ensure_ascii=False,allow_nan=False)+'\n').encode('utf8')


def sha(raw): return hashlib.sha256(raw).hexdigest()


def require_keys(value,keys,label):
    if type(value) is not dict or set(value)!=set(keys):
        raise ValueError(label+' has missing/unknown fields')


def text(value,label):
    if type(value) is not str or not value.strip(): raise ValueError(label+' must be nonblank')


def digest(value):
    if type(value) is not str or re.fullmatch('[0-9a-f]{64}',value) is None: raise ValueError('invalid SHA256')


def safe_path(path, *, exists=True):
    raw=str(path)
    if raw.startswith(('//','\\\\')): raise ValueError('network path forbidden')
    p=Path(os.path.abspath(path))
    for q in reversed((p,*p.parents)):
        try: s=q.lstat()
        except FileNotFoundError:
            if exists: raise
            continue
        if stat.S_ISLNK(s.st_mode) or getattr(s,'st_file_attributes',0)&1024:
            raise ValueError('symlink/reparse path forbidden')
    return p


def source_path(base,value):
    text(value,'source path')
    if Path(value).is_absolute(): return safe_path(value)
    if '\\' in value or ':' in value or any(x in ('','.','..') for x in value.split('/')):
        raise ValueError('unsafe relative source path')
    return safe_path(base.joinpath(*PurePosixPath(value).parts))


def read_bounded(path,limit):
    p=safe_path(path); before=p.stat()
    if not stat.S_ISREG(before.st_mode) or not 0<before.st_size<=limit: raise ValueError('file byte limit/type violated: '+str(p))
    fd=os.open(p,os.O_RDONLY|getattr(os,'O_NOFOLLOW',0)|getattr(os,'O_BINARY',0))
    with os.fdopen(fd,'rb') as f:
        opened=os.fstat(f.fileno());raw=f.read(limit+1);after=os.fstat(f.fileno())
    identity=lambda s:(s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns)
    if len(raw)!=before.st_size or identity(before)!=identity(opened) or identity(opened)!=identity(after) or identity(after)!=identity(safe_path(p).stat()):
        raise RuntimeError('input changed during bounded read')
    return raw


def decode_json(raw):
    def unique(items):
        d={}
        for k,v in items:
            if k in d: raise ValueError('duplicate JSON key '+k)
            d[k]=v
        return d
    def bad(s): raise ValueError('nonfinite JSON '+s)
    value=json.loads(raw,object_pairs_hook=unique,parse_constant=bad)
    _json_values(value)
    return value


def load_source_manifest(path, *, max_bytes=2_000_000,max_records=20):
    path=safe_path(path);raw=read_bounded(path,max_bytes);d=decode_json(raw)
    require_keys(d,{'schema','interface_policy','heldout_registry','homology_evidence','records'},'source manifest')
    if d['schema']!=SOURCE_SCHEMA or d['interface_policy']!=INTERFACE: raise ValueError('unsupported source manifest/interface')
    require_keys(d['heldout_registry'],{'source_datasets','parent_ids','source_ids'},'heldout registry')
    for items in d['heldout_registry'].values():
        if type(items) is not list or len(set(items))!=len(items): raise ValueError('registry must contain unique strings')
        for v in items:text(v,'registry identity')
    h=d['homology_evidence'];require_keys(h,{'status','method','provenance','summary'},'homology evidence')
    if h['status'] not in ('provided','not-performed'): raise ValueError('unknown homology status')
    text(h['method'],'homology method');text(h['provenance'],'homology provenance')
    if type(h['summary']) is not dict or len(canonical_bytes(h['summary']))>16384: raise ValueError('bounded homology summary object required')
    rows=d['records']
    if type(rows) is not list or not 1<=len(rows)<=max_records: raise ValueError('source record budget exceeded')
    ids=set()
    for row in rows:
        require_keys(row,ROW_FIELDS,'source record')
        for k in ('source_id','parent_id','ligand_chain'):text(row[k],k)
        if row['source_id'] in ids: raise ValueError('duplicate source_id')
        ids.add(row['source_id'])
        if row['split'] not in ('train','val','test'): raise ValueError('explicit train/val/test split required')
        require_keys(row['source'],{'path','sha256','format','dataset','license','origin'},'source identity')
        for k in ('path','dataset','license','origin'):text(row['source'][k],k)
        digest(row['source']['sha256'])
        if row['source']['format'] not in ('pdb','mmcif'):raise ValueError('unsupported source format')
        if type(row['model']) is not int or row['model']<1:raise ValueError('positive exact model required')
        if type(row['receptor_chains']) is not list or not row['receptor_chains']:raise ValueError('receptor chains required')
        for c in row['receptor_chains']:text(c,'receptor chain')
        if type(row['excluded_polymer_chains']) is not dict:raise ValueError('explicit excluded polymer roles required')
        for c,why in row['excluded_polymer_chains'].items():text(c,'excluded chain');text(why,'excluded reason')
        if row['nonpolymer_policy']!='exclude-and-report':raise ValueError('unsupported nonpolymer policy')
        if type(row['accept_polymer_backbone']) is not bool:raise ValueError('explicit polymer rule acceptance required')
        if row['homology_group'] is not None:text(row['homology_group'],'homology group')
        if type(row['scope']) is not dict or len(canonical_bytes(row['scope']))>16384:raise ValueError('bounded scope object required')
    return d,sha(raw),path.parent


def _heldout(row,registry):
    dataset=row['source']['dataset'].casefold()
    builtin=any(dataset.startswith(x) for x in ('pretzel','lnr','monomer','highfold','modpep','cabs','cremp'))
    return builtin or dataset in {x.casefold() for x in registry['source_datasets']} or row['parent_id'] in registry['parent_ids'] or row['source_id'] in registry['source_ids']


def validate_homology(data,base):
    evidence=data['homology_evidence']
    if evidence['status']!='provided': return False
    summary=evidence['summary']
    require_keys(summary,{'evidence_path','evidence_sha256'},'homology summary')
    digest(summary['evidence_sha256'])
    raw=read_bounded(source_path(base,summary['evidence_path']),2_000_000)
    if sha(raw)!=summary['evidence_sha256']:raise RuntimeError('homology evidence integrity mismatch')
    artifact=decode_json(raw)
    require_keys(artifact,{'schema','method','parameters','source_bindings','scope'},'homology artifact')
    if artifact['schema']!='joint-denovo-homology-evidence-v1':raise ValueError('unsupported homology artifact')
    text(artifact['method'],'homology artifact method')
    if artifact['method']!=evidence['method']:raise ValueError('homology method binding mismatch')
    for key in ('parameters','scope'):
        if type(artifact[key]) is not dict or len(canonical_bytes(artifact[key]))>16384:raise ValueError('bounded homology '+key+' required')
    bindings=artifact['source_bindings']
    if type(bindings) is not list or len(bindings)!=len(data['records']):raise ValueError('homology bindings must cover every source exactly')
    rows={r['source_id']:r for r in data['records']};seen=set()
    for binding in bindings:
        require_keys(binding,{'source_id','source_sha256','group_id'},'homology source binding')
        text(binding['source_id'],'binding source');text(binding['group_id'],'binding group');digest(binding['source_sha256'])
        source=binding['source_id']
        if source in seen or source not in rows:raise ValueError('duplicate/unknown homology source binding')
        seen.add(source);row=rows[source]
        if binding['source_sha256']!=row['source']['sha256'] or binding['group_id']!=row['homology_group']:
            raise ValueError('homology binding does not match frozen source/group')
    return True


def split_conflicts(rows,receptor_sequences):
    seen={};conflicts=[]
    for row in rows:
        keys=[('parent',row['parent_id']),('source-bytes',row['source']['sha256'])]
        if row['homology_group']:keys.append(('homology-group',row['homology_group']))
        keys += [('receptor-exact-sequence',s['exact_sequence_sha256']) for s in receptor_sequences.get(row['source_id'],[])]
        keys += [('receptor-observed-sequence',s['observed_sequence_sha256']) for s in receptor_sequences.get(row['source_id'],[]) if s.get('observed_sequence_sha256')]
        for key in keys:
            if key in seen and seen[key][0]!=row['split']:
                conflicts.append(dict(kind=key[0],identity=key[1],first_source=seen[key][1],second_source=row['source_id'],splits=[seen[key][0],row['split']]))
            else:seen[key]=(row['split'],row['source_id'])
    return conflicts


def _write(out,name,value, *, max_bytes=64*1024*1024):
    raw=canonical_bytes(value);p=out/name
    if len(raw)>max_bytes:raise RuntimeError('artifact serialization byte budget exceeded')
    with p.open('xb') as f:f.write(raw)
    return dict(path=name,sha256=sha(raw))


def prepare_dataset(manifest_path,library,output_dir, *, mode='audit',min_residues=None,max_residues=None,
                    trust_local_inputs=False,max_records=20,max_total_bytes=5_000_000,max_file_bytes=5_000_000,
                    max_atoms=100000,wall_seconds=120,export_test_targets=False):
    if not trust_local_inputs:raise ValueError('trusted local immutable inputs must be explicitly affirmed')
    if mode not in ('audit','build'):raise ValueError('mode must be audit/build')
    if type(export_test_targets) is not bool or export_test_targets and mode!='audit':raise ValueError('export_test_targets is an audit-only boolean option')
    if mode=='audit' and (min_residues is not None or max_residues is not None):raise ValueError('audit does not freeze length bounds')
    if mode=='build' and (type(min_residues) is not int or type(max_residues) is not int or not 1<=min_residues<=max_residues<=256):
        raise ValueError('build requires explicit 1 <= min <= max <=256')
    for x in (max_records,max_total_bytes,max_file_bytes,max_atoms,wall_seconds):
        if type(x) is not int or x<1:raise ValueError('budgets must be positive exact integers')
    data,manifest_hash,base=load_source_manifest(manifest_path,max_records=max_records)
    evidence_complete=validate_homology(data,base)
    out=safe_path(output_dir,exists=False)
    if out.exists():raise FileExistsError('output must be a fresh directory')
    paths=[source_path(base,r['source']['path']) for r in data['records']]
    if any(p.is_relative_to(out) for p in paths):raise ValueError('source input inside output tree')
    sizes=[p.stat().st_size for p in paths]
    if any(s<=0 or s>max_file_bytes for s in sizes) or sum(sizes)>max_total_bytes:raise ValueError('pre-admitted structure I/O budget exceeded')
    # Do not permit a huge catalog from malformed audit input; 256 is an
    # engineering cap, not a recommended scientific length range.
    catalog=(build_joint_catalog(library,min_residues=min_residues,max_residues=max_residues) if mode=='build' else None)
    out.mkdir(parents=True,exist_ok=False);start=time.monotonic();audits=[];prepared=[];targets=[];sequences={};catalogs={}
    try:
        for index,(row,path) in enumerate(zip(data['records'],paths)):
            if time.monotonic()-start>wall_seconds:raise TimeoutError('dataset wall budget exceeded')
            raw=read_bounded(path,max_file_bytes)
            if sha(raw)!=row['source']['sha256']:raise RuntimeError('source integrity mismatch')
            audit=dict(source_id=row['source_id'],parent_id=row['parent_id'],split=row['split'],source=dict(row['source']),
                       status='rejected',reasons=[],target_status='rejected',receptor_sequences=[],source_bytes=len(raw),homology_group=row['homology_group'])
            locked=_heldout(row,data['heldout_registry']) and row['split']!='test'
            if locked:audit['reasons'].append('heldout-source-cannot-be-relabelled-train-val')
            try:
                target_observation=parse_source(raw,row,target_only=True,max_bytes=max_file_bytes,max_atoms=max_atoms)
                target,context=target_values(target_observation)
                sequences[row['source_id']]=list(target_observation.sequences)
                target_observation_ref=_write(out,f'target-observation-{index:04d}.json',
                    dict(schema='joint-source-observation-v1',**target_observation.metadata(row)))
                audit.update(target_status='passed',receptor_sequences=list(target_observation.sequences),
                    scope=target_observation.scope,target_observation_ref=target_observation_ref)
                context['scope']=dict(context['scope'],target_observation_ref=target_observation_ref)
                if (mode=='build' or export_test_targets) and row['split']=='test':
                    tf=_write(out,f'target-{index:04d}.json',target);context['target_sha256']=tf['sha256']
                    cf=_write(out,f'target-context-{index:04d}.json',context)
                    targets.append(dict(target_id=row['source_id'],parent_id=row['parent_id'],split='test',target=tf,diagnostics=cf))
            except SourceRejected as e:
                audit['reasons'].append('target: '+str(e))
            try:
                obs=parse_source(raw,row,max_bytes=max_file_bytes,max_atoms=max_atoms)
                length=len(obs.sample.peptide.residues);audit['observed_length']=length
                if not 1<=length<=256:raise SourceRejected('length outside audit engineering cap [1,256]')
                selected=catalog
                if selected is None:
                    if length not in catalogs:catalogs[length]=build_joint_catalog(library,min_residues=length,max_residues=length)
                    selected=catalogs[length]
                observation_ref=_write(out,f'source-observation-{index:04d}.json',
                    dict(schema='joint-source-observation-v1',**obs.metadata(row)))
                audit['source_observation_ref']=observation_ref
                values=bind_source(obs,row,selected,observation_ref=observation_ref)
                audit.update(closure=values['provenance']['closure'],endpoint_status='passed',
                    source_observation=values['provenance']['source_observation'],catalog_sha256=selected.layout.catalog_sha256,
                    layout_fingerprint=selected.layout.fingerprint())
                if not audit['reasons']:
                    audit['status']='passed'
                    if mode=='build' and row['split'] in ('train','val'):
                        prepared.append((index,row,training_record(values,selected)))
            except SourceRejected as e:
                audit['endpoint_status']='rejected';audit['reasons'].append('endpoint: '+str(e))
            audits.append(audit)
        conflicts=split_conflicts(data['records'],sequences)
        locked=any('heldout-source-cannot-be-relabelled-train-val' in a['reasons'] for a in audits)
        reasons=[]
        if conflicts:reasons.append('cross-split-source-parent-receptor-or-homology-overlap')
        if locked:reasons.append('heldout-registry-violation')
        if len(sequences)!=len(data['records']):reasons.append('target-sequence-audit-incomplete')
        evidence=data['homology_evidence']
        if not evidence_complete:reasons.append('homology-evidence-or-group-coverage-incomplete')
        counts=Counter(row['split'] for _,row,_ in prepared)
        if not counts['train'] or not counts['val']:reasons.append('nonempty-admitted-train-and-val-required')
        if any(a['status']!='passed' and a['split'] in ('train','val') for a in audits):reasons.append('training-candidates-rejected-review-denominator')
        training_ref=None
        exported_counts=Counter()
        if mode=='build' and prepared and not conflicts and not locked:
            records=[]
            for index,row,record in prepared:
                ref=_write(out,f'record-{index:04d}.json',record_to_dict(record),max_bytes=8*1024*1024)
                records.append(dict(source_id=row['source_id'],parent_id=row['parent_id'],split=row['split'],**ref))
                exported_counts[row['split']]+=1
            training_ref=_write(out,'training-manifest.json',dict(schema='joint-training-manifest-v1',records=records))
        report=dict(schema='joint-denovo-data-audit-v1',mode=mode,source_manifest_sha256=manifest_hash,
            ccd_manifest_sha256=library.manifest_sha256,interface_policy=INTERFACE,candidates=len(audits),
            candidate_split_counts={split:sum(r['split']==split for r in data['records']) for split in ('train','val','test')},records=audits,
            accepted_length_distribution=dict(sorted(Counter(str(a['observed_length']) for a in audits if a['status']=='passed').items())),
            declared_length_bounds=None if mode=='audit' else dict(min_residues=min_residues,max_residues=max_residues),
            budget=dict(structure_bytes=sum(sizes),files=len(paths),max_total_bytes=max_total_bytes,elapsed_seconds=time.monotonic()-start),
            split_conflicts=conflicts,heldout_registry=data['heldout_registry'],homology_evidence=evidence,
            independent_homology_verification=False,training_ready=mode=='build' and not reasons,
            readiness_reasons=reasons,training_started=False,optimizer_steps=0,
            scope='observed-source/catalog consistency; not binding, assembly or physical-geometry acceptance')
        audit_ref=_write(out,'audit.json',report)
        target_ref=None
        if mode=='build' or export_test_targets:target_ref=_write(out,'target-manifest.json',dict(schema='joint-denovo-target-manifest-v1',interface_policy=INTERFACE,targets=targets))
        receipt=dict(schema='joint-denovo-build-receipt-v1' if mode=='build' else 'joint-denovo-audit-receipt-v1',
            mode=mode,source_manifest_sha256=manifest_hash,ccd_manifest_sha256=library.manifest_sha256,
            min_residues=min_residues,max_residues=max_residues,interface_policy=INTERFACE,
            training_ready=mode=='build' and not reasons,readiness_reasons=reasons,
            homology_status='declared-groups-not-independently-verified' if evidence_complete else 'not-performed',
            artifacts=dict(training_manifest=training_ref,target_manifest=target_ref,audit=audit_ref),
            counts=dict(candidates=len(audits),endpoint_passed=sum(a.get('endpoint_status')=='passed' for a in audits),
                endpoint_rejected=sum(a.get('endpoint_status')!='passed' for a in audits),train=exported_counts['train'],val=exported_counts['val'],
                test=sum(r['split']=='test' for r in data['records']),targets=len(targets)),training_started=False,optimizer_steps=0)
        _write(out,'receipt.json',receipt)
        return receipt
    except Exception as e:
        _write(out,'failure.json',dict(schema='joint-denovo-data-failure-v1',status='aborted-infrastructure-or-configuration',
            error_type=type(e).__name__,error=str(e),completed_candidates=len(audits),training_started=False,optimizer_steps=0))
        raise
