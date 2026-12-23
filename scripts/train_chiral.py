"""Fail-closed chiral training pilot: preflight by default, --train to optimize.

Only the fixed author train/val indices of PepBench/CPCore are admitted as input
scopes. This is not homology decontamination, chemical admission, a benchmark,
fine-tuning, or resumable training. Every invocation initializes random weights.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, fields, is_dataclass
import hashlib
import json
import math
from pathlib import Path
import re
import sys
import time


SCHEMA = 'cyclopeptide-chiral-pilot/v1'
DEFAULT_STAGED_BYTES = 256 * 1024 * 1024


def parser():
    root = Path(__file__).resolve().parents[1]
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', required=True, choices=('pepbench', 'cpcore'))
    p.add_argument('--data-root', type=Path, default=root / 'data/raw/acquired-20261223')
    p.add_argument('--ccd-library', type=Path, default=root / 'data/raw/ccd-bridge-20261224')
    p.add_argument('--integrity-cache', type=Path, help='Optional loader integrity JSON file; no implicit cache.')
    p.add_argument('--output-dir', type=Path, required=True, help='New directory; existing paths are refused.')
    p.add_argument('--parent-map', type=Path, help='Complete full-index source_id -> parent_id JSON object.')
    p.add_argument('--max-train', type=int, default=4, help='Author index prefix count, not random sampling.')
    p.add_argument('--max-val', type=int, default=2, help='Author index prefix count, not random sampling.')
    p.add_argument('--all', action='store_true', help='Select full author splits; requires explicit byte budget.')
    p.add_argument('--max-staged-bytes', type=int, help='Encoded tensor budget including trainer snapshot copy, not RSS.')
    p.add_argument('--epochs', type=int, default=3)
    p.add_argument('--hidden', type=int, default=16)
    p.add_argument('--lr', type=float, default=1e-6)
    p.add_argument('--batch-size', type=int, default=2, help='Graphs per SGD update, not atoms.')
    p.add_argument('--alpha', type=float, default=.5, help='(1-alpha)*global + alpha*repair.')
    p.add_argument('--max-grad-norm', type=float, default=1.)
    p.add_argument('--noise-scale', type=float, default=5., help='Receptor-centered Gaussian sigma, angstrom.')
    p.add_argument('--retained-fraction', type=float, default=.5, help='Retain graph-index prefix in endpoint corruption.')
    p.add_argument('--seed', type=int, default=20261224)
    p.add_argument('--t-global', type=float, default=.35)
    p.add_argument('--t-repair', type=float, default=.65)
    p.add_argument('--device', default='cpu', help='Training device: cpu, cuda, cuda:<index>; never falls back.')
    p.add_argument('--threads', type=int, default=1)
    p.add_argument('--max-ligand-atoms', type=int, default=512)
    p.add_argument('--max-target-atoms', type=int, default=5000)
    p.add_argument('--receptor-chain')
    p.add_argument('--peptide-chain')
    p.add_argument('--accept-polymer-backbone', action='store_true')
    p.add_argument('--allow-terminal-oxt-absence', action='store_true')
    p.add_argument('--allow-asp-lys-lactam', action='store_true')
    p.add_argument('--train', action='store_true', help='Explicitly authorize optimizer steps after successful preflight.')
    return p


def validate_options(args):
    bounds = {'max_train': 1000000, 'max_val': 1000000, 'epochs': 1000,
              'hidden': 256, 'batch_size': 1000000, 'threads': 64,
              'max_ligand_atoms': 4096, 'max_target_atoms': 50000}
    for name, upper in bounds.items():
        if not 1 <= getattr(args, name) <= upper:
            raise ValueError(f'{name.replace("_", "-")} must be in [1,{upper}]')
    for name, upper in (('lr', 1.), ('max_grad_norm', 1e6), ('noise_scale', 1e4)):
        value = getattr(args, name)
        if not math.isfinite(value) or not 0 < value <= upper:
            raise ValueError(f'{name.replace("_", "-")} must be finite and in (0,{upper}]')
    for name in ('alpha', 't_global', 't_repair'):
        value = getattr(args, name)
        if not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError(f'{name.replace("_", "-")} must be finite and in [0,1]')
    if not math.isfinite(args.retained_fraction) or not 0 < args.retained_fraction < 1:
        raise ValueError('retained-fraction must be finite and in (0,1)')
    if not 0 <= args.seed < 2**63:
        raise ValueError('seed must be in [0,2**63)')
    if not re.fullmatch(r'cpu|cuda(?::[0-9]{1,6})?', args.device):
        raise ValueError('device must be cpu, cuda, or cuda:<index>')
    if args.all and args.max_staged_bytes is None:
        raise ValueError('--all requires explicit --max-staged-bytes; all encoded pairs stay in CPU memory')
    if args.max_staged_bytes is not None and not 1 <= args.max_staged_bytes <= 2**50:
        raise ValueError('max-staged-bytes must be in [1,2**50]')
    if args.dataset == 'cpcore' and (args.receptor_chain is None or args.peptide_chain is None):
        raise ValueError('CPCore requires explicit --receptor-chain R --peptide-chain L (or reviewed roles)')
    for chain in (args.receptor_chain, args.peptide_chain):
        if chain is not None and (len(chain) != 1 or chain.isspace()):
            raise ValueError('chain roles must be single non-whitespace characters')
    if args.receptor_chain is not None and args.receptor_chain == args.peptide_chain:
        raise ValueError('receptor and peptide chains must differ')
    if args.output_dir.exists() or args.output_dir.is_symlink():
        raise FileExistsError(f'output directory already exists: {args.output_dir}')
    if args.integrity_cache is not None:
        cache = args.integrity_cache.resolve()
        if args.output_dir.resolve() == cache or args.output_dir.resolve() in cache.parents:
            raise ValueError('integrity-cache must be outside output-dir')
        if args.parent_map is not None and cache == args.parent_map.resolve():
            raise ValueError('integrity-cache may not overwrite parent-map')
        if args.ccd_library.resolve() == cache or args.ccd_library.resolve() in cache.parents:
            raise ValueError('integrity-cache may not overwrite CCD reference inputs')


def _json_bytes(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=True,
                      allow_nan=False).encode('utf8')


def _digest(value):
    return hashlib.sha256(_json_bytes(value)).hexdigest()


def _write_json(path, value):
    with path.open('x', encoding='utf8') as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write('\n')


def _unique_object(rows):
    result = {}
    for key, value in rows:
        if key in result:
            raise ValueError(f'duplicate parent-map key: {key}')
        result[key] = value
    return result


def read_parent_map(path):
    if path is None:
        return None
    if path.stat().st_size > 64 * 1024 * 1024:
        raise ValueError('parent-map exceeds 64 MiB')
    result = json.loads(path.read_text(encoding='utf8'), object_pairs_hook=_unique_object)
    if type(result) is not dict or any(type(k) is not str or type(v) is not str
            or not k.strip() or not v.strip() for k, v in result.items()):
        raise ValueError('parent-map must be a source_id -> nonblank parent_id JSON object')
    return result


def parent_id(dataset, sample_id):
    pattern = (r'.*_pdb([0-9A-Za-z]{4})' if dataset == 'pepbench'
               else r'AF-([A-Z0-9]+)-F[0-9]+_.*')
    match = re.fullmatch(pattern, sample_id)
    if match is None:
        raise ValueError(f'unknown parent encoding for {dataset}:{sample_id}; provide complete --parent-map')
    return ('pdb:' + match[1].lower()) if dataset == 'pepbench' else ('uniprot:' + match[1])


def select_scope(datasets, args, explicit_parents=None):
    """Freeze complete selected identities before any archive iteration."""
    from cyclopeptide.flow.split_scoped_loading import ManifestEntry
    full, selected, selected_entries = [], [], {}
    seen = set()
    for split in ('train', 'val'):
        entries = datasets[split].entries
        limit = len(entries) if args.all else getattr(args, f'max_{split}')
        if limit > len(entries):
            raise ValueError(f'{split}: requested {limit} but index contains only {len(entries)}; no silent truncation')
        selected_entries[split] = tuple(entries[:limit])
        for index, entry in enumerate(entries):
            source = f'{args.dataset}:{entry.sample_id}'
            if source in seen:
                raise ValueError(f'duplicate source across full indices: {source}')
            seen.add(source)
            if explicit_parents is not None:
                if source not in explicit_parents:
                    raise ValueError(f'parent-map missing source: {source}')
                parent = explicit_parents[source]
            else:
                parent = parent_id(args.dataset, entry.sample_id)
            row = dict(source_id=source, parent_id=parent, split=split,
                       index_position=index, sample_id=entry.sample_id,
                       receptor_chain=entry.receptor_chain, peptide_chain=entry.peptide_chain)
            full.append(row)
            if index < limit:
                selected.append(row)
    if explicit_parents is not None and set(explicit_parents) != seen:
        raise ValueError('parent-map contains unknown source IDs outside the complete train/val indices')

    def overlap(rows):
        parents = {split: {r['parent_id'] for r in rows if r['split'] == split}
                   for split in ('train', 'val')}
        shared = parents['train'] & parents['val']
        return dict(parent_overlap_count=len(shared), parent_overlap_examples=sorted(shared)[:100],
                    examples_truncated=len(shared) > 100,
                    affected_samples={split: sum(r['parent_id'] in shared and r['split'] == split
                                                for r in rows) for split in parents},
                    unique_parents={split: len(value) for split, value in parents.items()})

    selected_audit, full_audit = overlap(selected), overlap(full)
    manifest = dict(schema=SCHEMA, selection='full-author-indices' if args.all else 'author-index-prefix',
                    selection_is_random=False, selected=selected,
                    selected_manifest_sha256=_digest(selected),
                    full_parent_manifest_sha256=_digest(full), full_source_counts={
                        split: len(datasets[split].entries) for split in datasets},
                    selected_parent_audit=selected_audit, full_parent_audit=full_audit,
                    parent_policy='explicit-complete-map' if explicit_parents is not None else 'strict-source-name-v1',
                    split_scope='pilot-not-homology-validated',
                    warning='Different PDB/accession parents do not establish homology decontamination; no repartitioning.',
                    data_provenance={split: datasets[split].provenance for split in datasets})
    entries = tuple(ManifestEntry(row['source_id'], row['parent_id'], row['split']) for row in selected)
    return entries, selected_entries, manifest


def _source_hashes():
    root = Path(__file__).resolve().parents[1]
    # Hash all implementation modules, not only this wrapper's direct imports.
    paths = [Path(__file__).resolve()] + sorted((root / 'src/cyclopeptide').rglob('*.py'))
    return {str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}


def _tensor_bytes(value):
    import torch
    if isinstance(value, torch.Tensor):
        return value.numel() * value.element_size()
    if is_dataclass(value):
        return sum(_tensor_bytes(getattr(value, field.name)) for field in fields(value))
    return 0


def _loss(model, pair, alpha):
    from cyclopeptide.data.chiral_loading import fixed_bond_categories, fixed_vocabularies
    from cyclopeptide.flow.torch_chiral_loss import chiral_cfm_loss
    return chiral_cfm_loss(
        model, condition=pair.condition, vocabularies=fixed_vocabularies(),
        bond_categories=fixed_bond_categories(), start_global=pair.start_global,
        endpoint_global=pair.endpoint, t_global=pair.t_global, start_repair=pair.start_repair,
        endpoint_repair=pair.endpoint, t_repair=pair.t_repair, retained_mask=pair.retained_mask, alpha=alpha)


def _probe(model, pair, alpha):
    import torch
    model.zero_grad(set_to_none=True)
    try:
        with torch.enable_grad():
            losses = _loss(model, pair, alpha)
            if not all(torch.isfinite(getattr(losses, name)).item() for name in ('glob', 'repair', 'total')):
                raise ValueError('nonfinite branch loss')
            losses.total.backward()
        gradients = [p.grad for p in model.parameters() if p.grad is not None]
        if not gradients or not all(torch.isfinite(g).all().item() for g in gradients):
            raise ValueError('missing or nonfinite gradients')
        return dict(loss={name: float(getattr(losses, name).detach()) for name in ('glob', 'repair', 'total')},
                    finite_gradients=True, max_abs_gradient=max(float(g.abs().max()) for g in gradients),
                    intermediate_geometry={name: dict(valid=int(mask.sum()), declared=mask.numel())
                        for name, mask in (('glob', losses.glob_valid), ('repair', losses.repair_valid))})
    finally:
        model.zero_grad(set_to_none=True)


def _compact_score(score):
    return dict(glob=score.glob, repair=score.repair, total=score.total,
                intermediate_geometry={branch: dict(
                    valid=sum(sum(getattr(row, f'{branch}_valid')) for row in score.masks),
                    declared=sum(len(getattr(row, f'{branch}_valid')) for row in score.masks))
                    for branch in ('glob', 'repair')})


def run(args, state):
    import torch
    from cyclopeptide.data.loading import build_dataset, StructureIterableDataset
    from cyclopeptide.data.chemical_bridge import ChemicalBridgePolicy, build_chemical_complex, load_reference_library
    from cyclopeptide.data.chiral_loading import (bind_chemical_model, build_chemical_pair,
        create_chemical_adapter, fixed_model_dimensions, fixed_vocabularies, fixed_bond_categories)
    from cyclopeptide.flow.torch_chiral_adapter import ChiralDiagnosticSink
    from cyclopeptide.flow.torch_chiral_training import ChiralTrainingOptions, train_torch_chiral_velocity
    from cyclopeptide.flow.torch_chiral_velocity import TorchChiralAtomVelocity

    started = time.monotonic()
    out = args.output_dir
    budget = args.max_staged_bytes if args.max_staged_bytes is not None else DEFAULT_STAGED_BYTES
    state['stage'] = 'configuration'
    config = dict(schema=SCHEMA, arguments={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                  initialization='random', preflight_device='cpu', training_device=args.device,
                  effective_max_staged_bytes=budget, torch_version=str(torch.__version__),
                  optimizer='SGD, momentum=0, weight_decay=0, no scheduler, no AMP',
                  shuffle=True, resample_optimization_times=True, dtype='float32',
                  source_sha256=_source_hashes(),
                  scope='pilot-not-homology-validated',
                  memory_scope='Budget counts pair tensor bytes twice (CLI and trainer snapshot), not RSS, autograd, model, Python provenance or trainer history masks (which grow with epochs*samples*centers).',
                  repair_scope='Fixed graph-index-prefix training-endpoint corruption; not blind repair initialization.')
    _write_json(out / 'config.json', config)
    if args.device != 'cpu':
        if not torch.cuda.is_available():
            raise ValueError('CUDA requested but unavailable; no CPU fallback')
        index = torch.cuda.current_device() if args.device == 'cuda' else int(args.device[5:])
        if index >= torch.cuda.device_count():
            raise ValueError('requested CUDA index unavailable; no CPU fallback')
    if args.all:
        print('WARNING: --all retains all encoded pairs on CPU and the trainer copies them; archive scans may be long. '
              'Byte budget is not a total RAM cap.', file=sys.stderr)
    explicit_parents = read_parent_map(args.parent_map)
    state['stage'] = 'index-and-integrity'
    datasets = {split: build_dataset(args.data_root, args.dataset, split,
                receptor_chain=args.receptor_chain, peptide_chain=args.peptide_chain,
                integrity_cache=args.integrity_cache, shuffle_buffer=0, seed=args.seed)
                for split in ('train', 'val')}
    manifest, selected_entries, manifest_report = select_scope(datasets, args, explicit_parents)
    parent_policy_allows = not bool(manifest_report['selected_parent_audit']['parent_overlap_count'])
    parent_policy_blockers = [] if parent_policy_allows else ['selected train/val parent overlap']
    manifest_report['parent_policy_allows_training'] = parent_policy_allows
    manifest_report['parent_policy_blockers'] = parent_policy_blockers
    _write_json(out / 'manifest.json', manifest_report)
    if not parent_policy_allows and (args.train or not args.all):
        raise ValueError('selected train/val parent identity overlaps; no automatic repartition or override')
    state['stage'] = 'reference-library'
    library = load_reference_library(args.ccd_library)
    policy = ChemicalBridgePolicy(args.accept_polymer_backbone, args.allow_terminal_oxt_absence,
                                  args.allow_asp_lys_lactam)
    model_args = dict(**fixed_model_dimensions(), hidden=args.hidden, length_eps=1e-6,
                      area_eps=1e-6, volume_eps=1e-6, coordinate_unit='angstrom')
    with torch.random.fork_rng(devices=[]):
        # Seed CPU model initialization only; do not initialize or seed unrelated GPUs.
        torch.random.default_generator.manual_seed(args.seed)
        model = TorchChiralAtomVelocity(**model_args)
    bind_chemical_model(model)
    model.eval()
    initial = [p.detach().clone() for p in model.parameters()]
    identities = {entry.source_id: entry for entry in manifest}
    pairs, rows, scans = {}, [], {}
    bytes_staged = 0
    state['stage'] = 'conversion-and-preflight'
    for split in ('train', 'val'):
        source = datasets[split]
        subset = StructureIterableDataset(source.archive, selected_entries[split], source=source.source,
                    split=split, shuffle_buffer=0, seed=args.seed, index_path=source.index_path,
                    index_sha256=source.index_sha256)
        scan_start = time.monotonic()
        iterator = iter(subset)
        expected = {f'{args.dataset}:{entry.sample_id}' for entry in selected_entries[split]}
        seen = set()
        state['split'] = split
        try:
            while True:
                state['source_id'] = None
                state['remaining_source_ids'] = sorted(expected - seen)[:16]
                try:
                    sample = next(iterator)
                except StopIteration:
                    break
                sid = f'{args.dataset}:{sample.sample_id}'
                state['source_id'] = sid
                if sid not in expected or sid in seen or sample.split != split or sample.source != args.dataset:
                    raise ValueError(f'loader yielded unexpected/duplicate identity: {sid}')
                entry = identities[sid]
                # Refuse oversized structures before constructing per-atom chemical evidence.
                if len(sample.peptide.atoms) > args.max_ligand_atoms or len(sample.receptor.atoms) > args.max_target_atoms:
                    raise ValueError('raw structure exceeds atom budget; no cropping performed')
                chemical = build_chemical_complex(sample, library, policy=policy)
                n, m = len(chemical.graph.atoms), len(chemical.target.coordinates)
                if n < 2 or n > args.max_ligand_atoms or m > args.max_target_atoms:
                    raise ValueError('chemical graph exceeds atom budget or cannot form a proper retained subset')
                retained_count = max(1, min(n - 1, math.floor(n * args.retained_fraction)))
                adapter = create_chemical_adapter(model, chemical, sink=ChiralDiagnosticSink())
                pair = build_chemical_pair(adapter, chemical, seed=args.seed, source_id=sid,
                            parent_id=entry.parent_id, retained_indices=tuple(range(retained_count)),
                            t_global=args.t_global, t_repair=args.t_repair, noise_scale=args.noise_scale,
                            training_endpoint_corruption=True)
                pair_bytes = _tensor_bytes(pair)
                if 2 * (bytes_staged + pair_bytes) > budget:
                    raise ValueError(f'encoded staging budget exceeded at {sid}: need {2 * (bytes_staged + pair_bytes)} bytes')
                probe = _probe(model, pair, args.alpha)
                provenance = chemical.provenance
                row = dict(source_id=sid, parent_id=entry.parent_id, split=split,
                           archive_member=sample.archive_member, pdb_sha256=sample.pdb_sha256,
                           source_md5=sample.source_md5, raw_model=sample.model,
                           graph_sha256=hashlib.sha256(_json_bytes(asdict(chemical.graph))).hexdigest(),
                           reference_manifest_sha256=library.manifest_sha256,
                           chemical_provenance_sha256=_digest(provenance),
                           coordinate_frame=chemical.coordinate_frame, coordinate_unit=chemical.coordinate_unit,
                           ligand_atoms=n, target_atoms=m, bonds=len(chemical.graph.bonds),
                           stereo_centers=len(chemical.stereo.centers), retained_count=retained_count,
                           retained_policy='graph-index-prefix, clamp floor(N*fraction) to [1,N-1]',
                           tensor_bytes=pair_bytes, **probe)
                pairs[sid] = pair
                rows.append(row)
                bytes_staged += pair_bytes
                seen.add(sid)
                state['completed_samples'] = len(rows)
                del chemical, adapter, pair, sample
            if seen != expected:
                raise ValueError(f'missing selected source IDs: {sorted(expected - seen)[:16]}')
        finally:
            close = getattr(iterator, 'close', None)
            if callable(close):
                close()
        scans[split] = dict(seconds=round(time.monotonic() - scan_start, 6), exhausted=True,
                            selected_count=len(seen), note='Single subset scan; compressed archives may still scan all members.')
    state['source_id'] = None
    state['remaining_source_ids'] = []
    state['split'] = None
    unchanged = all(torch.equal(before, after.detach()) for before, after in zip(initial, model.parameters()))
    if not unchanged:
        raise RuntimeError('preflight modified model parameters')
    report = dict(schema=SCHEMA, status='passed', optimizer_steps=0, training_started=False,
                  model_parameters_unchanged=True, finite_gradients=True,
                  parent_policy_allows_training=parent_policy_allows,
                  parent_policy_blockers=parent_policy_blockers,
                  scope='conversion and fixed-time loss/gradient check only; no structural quality claim',
                  selected_manifest_sha256=manifest_report['selected_manifest_sha256'],
                  reference_manifest_sha256=library.manifest_sha256, policy=asdict(policy),
                  model_args=model_args, model_extra_state=model.get_extra_state(),
                  encoded_tensor_bytes=bytes_staged, budgeted_two_copy_bytes=2 * bytes_staged,
                  preflight_device='cpu', scans=scans, samples=rows,
                  provenance_scope='Compact hashes only; retain original archives, indices and CCD library to reproduce per-atom chemistry evidence.',
                  elapsed_seconds=round(time.monotonic() - started, 6))
    _write_json(out / 'preflight.json', report)
    if not args.train:
        return dict(status='preflight-passed', output_dir=str(out), training_started=False,
                    optimizer_steps=0, selected_samples=len(rows),
                    parent_policy_allows_training=parent_policy_allows,
                    parent_policy_blockers=parent_policy_blockers)

    state['stage'] = 'training'
    state['training_started'] = True
    # The existing trainer clones all encoded pairs. Drop each CLI-owned pair as
    # it is fetched; peak accounting above conservatively allowed both copies.
    result = train_torch_chiral_velocity(manifest, fetcher=pairs.pop, model=model,
                vocabularies=fixed_vocabularies(), bond_categories=fixed_bond_categories(),
                epochs=args.epochs, learning_rate=args.lr, alpha=args.alpha,
                training_options=ChiralTrainingOptions(device=args.device, batch_size=args.batch_size,
                    seed=args.seed, shuffle=True, resample_times=True, max_grad_norm=args.max_grad_norm))
    state['optimizer_steps'] = result.optimizer_steps
    state['stage'] = 'export'
    best = result.best_model.cpu()
    payload = dict(schema=SCHEMA, artifact_kind='trusted-local-inference-only', initialization='random',
                   model_class='TorchChiralAtomVelocity', model_args=model_args, dtype='float32',
                   state_dict=best.state_dict(), extra_state=best.get_extra_state(),
                   best_epoch=result.best_epoch, optimizer_steps=result.optimizer_steps,
                   selected_manifest_sha256=manifest_report['selected_manifest_sha256'],
                   reference_manifest_sha256=library.manifest_sha256,
                   source_sha256=config['source_sha256'], chemical_policy=asdict(policy),
                   optimizer_state_present=False)
    # Write only. No user-supplied pickle or checkpoint is ever loaded by this CLI.
    with (out / 'best.pt').open('xb') as stream:
        torch.save(payload, stream)
    artifact = dict(schema=SCHEMA, file='best.pt', sha256=hashlib.sha256((out / 'best.pt').read_bytes()).hexdigest(),
                    artifact_kind='trusted-local-inference-only', optimizer_state_present=False,
                    initialization='random', model_args=model_args, dtype='float32',
                    extra_state=best.get_extra_state(), chemical_policy=asdict(policy),
                    selected_manifest_sha256=manifest_report['selected_manifest_sha256'],
                    reference_manifest_sha256=library.manifest_sha256,
                    best_epoch=result.best_epoch, optimizer_steps=result.optimizer_steps,
                    warning='Not resume or fine-tuning support; may select epoch zero. Only load trusted local artifacts; preserve numeric bond-category keys from best.pt.')
    _write_json(out / 'best.metadata.json', artifact)
    history = dict(schema=SCHEMA, status='completed', training_started=True,
                   optimizer_steps=result.optimizer_steps, best_epoch=result.best_epoch,
                   best_val_total=result.val[result.best_epoch].total,
                   initialization='random', scope='pilot-not-homology-validated',
                   metric='mean over graphs of 3N-normalized velocity MSE; total=(1-alpha)*glob+alpha*repair',
                   geometry_scope='Intermediate masks are validity diagnostics, not endpoint chirality accuracy.',
                   test_evaluated=False, alpha=args.alpha, epochs=args.epochs,
                   epochs_include_zero=True, training_options=asdict(result.training_options),
                   selected_manifest_sha256=manifest_report['selected_manifest_sha256'],
                   full_parent_audit=manifest_report['full_parent_audit'],
                   train=[_compact_score(score) for score in result.train],
                   val=[_compact_score(score) for score in result.val],
                   elapsed_seconds=round(time.monotonic() - started, 6))
    _write_json(out / 'history.json', history)
    return dict(status='training-completed', output_dir=str(out), training_started=True,
                optimizer_steps=result.optimizer_steps, best_epoch=result.best_epoch)


def main(argv=None):
    args = parser().parse_args(argv)
    validate_options(args)
    # Validate syntax and output protection before importing optional PyTorch.
    args.output_dir.mkdir(parents=True, exist_ok=False)
    state = dict(training_started=False, optimizer_steps=0, stage='imports', source_id=None,
                 completed_samples=0, remaining_source_ids=[])
    old_threads = None
    try:
        import torch
        old_threads = torch.get_num_threads()
        torch.set_num_threads(args.threads)
        summary = run(args, state)
        print(json.dumps(summary, allow_nan=False))
        return 0
    except Exception as error:
        failure = dict(schema=SCHEMA, status='failed', error_type=type(error).__name__, error=str(error), **state)
        if state['stage'] == 'training':
            failure['optimizer_steps'] = None
        # Optimization can fail after updates; never misreport an unknown partial
        # count as zero and never attempt a silent recovery or sample skip.
        _write_json(args.output_dir / 'failure.json', failure)
        raise
    finally:
        if old_threads is not None:
            torch.set_num_threads(old_threads)


def entrypoint(argv=None):
    try:
        return main(argv)
    except (ValueError, TypeError, OSError, RuntimeError, KeyError, ImportError) as error:
        print(json.dumps(dict(status='failed', error_type=type(error).__name__, error=str(error)),
                         ensure_ascii=False), file=sys.stderr)
        return 2


if __name__ == '__main__':
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
    raise SystemExit(entrypoint())
