"""Bounded real-structure chemical encoding and gradient check, without training."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time


def parser():
    root = Path(__file__).resolve().parents[1]
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', required=True, choices=('pepbench', 'protfrag', 'cpcore'))
    p.add_argument('--data-root', type=Path, default=root / 'data/raw/acquired-20261223')
    p.add_argument('--ccd-library', type=Path, default=root / 'data/raw/ccd-bridge-20261224')
    p.add_argument('--split', default='train', choices=('train', 'val', 'valid'))
    p.add_argument('--integrity-cache', type=Path)
    p.add_argument('--receptor-chain')
    p.add_argument('--peptide-chain')
    p.add_argument('--max-samples', type=int, default=1)
    p.add_argument('--max-ligand-atoms', type=int, default=512)
    p.add_argument('--max-target-atoms', type=int, default=5000)
    p.add_argument('--seed', type=int, default=20261224)
    p.add_argument('--hidden', type=int, default=16)
    p.add_argument('--noise-scale', type=float, default=5.0)
    p.add_argument('--accept-polymer-backbone', action='store_true',
                   help='Accept the declared residue-order peptide bond policy (not distance inference).')
    p.add_argument('--allow-terminal-oxt-absence', action='store_true')
    p.add_argument('--allow-asp-lys-lactam', action='store_true')
    p.add_argument('--output', type=Path, help='New JSON report; existing files are never overwritten.')
    return p


def validate_options(args):
    import math
    if not 1 <= args.max_samples <= 16:
        raise ValueError('max-samples must be in [1,16] for this bounded inspection command')
    if min(args.max_ligand_atoms, args.max_target_atoms, args.hidden) <= 0:
        raise ValueError('atom limits and hidden must be positive')
    if not 0 <= args.seed < 2**63:
        raise ValueError('seed must be in [0,2**63)')
    if not math.isfinite(args.noise_scale) or args.noise_scale <= 0:
        raise ValueError('noise-scale must be positive and finite')
    if args.output is not None and args.output.exists():
        raise FileExistsError(f'report already exists: {args.output}')


def inspect_sample(model, chemical, sample, args):
    import torch
    from cyclopeptide.data.chiral_loading import (
        build_chemical_pair, create_chemical_adapter, fixed_bond_categories,
        fixed_vocabularies,
    )
    from cyclopeptide.flow.torch_chiral_adapter import ChiralDiagnosticSink
    from cyclopeptide.flow.torch_chiral_loss import chiral_cfm_loss

    n = len(chemical.graph.atoms)
    m = len(chemical.target.coordinates)
    if n > args.max_ligand_atoms or m > args.max_target_atoms:
        raise ValueError(f'graph exceeds inspection atom budget: ligand={n}, target={m}; no cropping performed')
    adapter = create_chemical_adapter(model, chemical, sink=ChiralDiagnosticSink())
    source_id = f'{args.dataset}:{sample.sample_id}'
    retained = tuple(range(max(1, n // 2)))
    pair = build_chemical_pair(
        adapter, chemical, seed=args.seed, source_id=source_id,
        parent_id=f'inspection-only:{source_id}', retained_indices=retained,
        t_global=0.35, t_repair=0.65, noise_scale=args.noise_scale,
        training_endpoint_corruption=True,
    )
    model.zero_grad(set_to_none=True)
    losses = chiral_cfm_loss(
        model, condition=pair.condition, vocabularies=fixed_vocabularies(),
        bond_categories=fixed_bond_categories(), start_global=pair.start_global,
        endpoint_global=pair.endpoint, t_global=pair.t_global,
        start_repair=pair.start_repair, endpoint_repair=pair.endpoint,
        t_repair=pair.t_repair, retained_mask=pair.retained_mask, alpha=0.5,
    )
    losses.total.backward()
    gradients = [p.grad for p in model.parameters() if p.grad is not None]
    if not gradients or not all(torch.isfinite(g).all().item() for g in gradients):
        raise ValueError('missing or nonfinite gradients')
    result = {
        'sample_id': sample.sample_id, 'source': sample.source, 'split': sample.split,
        'archive_member': sample.archive_member, 'pdb_sha256': sample.pdb_sha256,
        'ligand_atoms': n, 'target_atoms': m, 'bonds': len(chemical.graph.bonds),
        'stereo_centers': len(chemical.stereo.centers),
        'endpoint_shape': list(pair.endpoint.shape),
        'bond_index_shape': list(pair.condition.bond_index.shape),
        'tetrahedra': pair.condition.tetrahedra.tolist(),
        'target_sign': pair.condition.target_sign.tolist(),
        'retained_count': int(pair.retained_mask.sum().item()),
        'loss': {name: float(getattr(losses, name).detach()) for name in ('glob', 'repair', 'total')},
        'intermediate_geometry_masks': {
            'glob': losses.glob_valid.tolist(), 'repair': losses.repair_valid.tolist(),
        },
        'finite_gradients': True,
        'max_abs_gradient': max(float(g.abs().max()) for g in gradients),
        'chemical_provenance': chemical.provenance,
    }
    model.zero_grad(set_to_none=True)
    return result


def main(argv=None):
    args = parser().parse_args(argv)
    validate_options(args)
    import torch
    from cyclopeptide.data import build_dataset
    from cyclopeptide.data.chemical_bridge import (
        ChemicalBridgePolicy, build_chemical_complex, load_reference_library,
    )
    from cyclopeptide.data.chiral_loading import bind_chemical_model, fixed_model_dimensions
    from cyclopeptide.flow.torch_chiral_velocity import TorchChiralAtomVelocity

    started = time.monotonic()
    library = load_reference_library(args.ccd_library)
    policy = ChemicalBridgePolicy(
        accept_polymer_backbone=args.accept_polymer_backbone,
        allow_unobserved_terminal_oxt=args.allow_terminal_oxt_absence,
        allow_asp_lys_lactam=args.allow_asp_lys_lactam,
    )
    options = dict(receptor_chain=args.receptor_chain, peptide_chain=args.peptide_chain,
                   shuffle_buffer=0, seed=args.seed)
    if args.integrity_cache is not None:
        options['integrity_cache'] = args.integrity_cache
    dataset = build_dataset(args.data_root, args.dataset, args.split, **options)
    # Seed this diagnostic model only; preserve caller global CPU RNG state.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(args.seed)
        model = TorchChiralAtomVelocity(
            **fixed_model_dimensions(), hidden=args.hidden, length_eps=1e-6,
            area_eps=1e-6, volume_eps=1e-6, coordinate_unit='angstrom',
        )
    bind_chemical_model(model)
    model.eval()
    initial = [p.detach().clone() for p in model.parameters()]
    results = []
    iterator = iter(dataset)
    try:
        for _ in range(args.max_samples):
            try:
                sample = next(iterator)
            except StopIteration:
                break
            try:
                chemical = build_chemical_complex(sample, library, policy=policy)
                results.append(inspect_sample(model, chemical, sample, args))
            except (ValueError, TypeError, RuntimeError) as exc:
                raise ValueError(f'{args.dataset}:{sample.sample_id}: {exc}') from exc
    finally:
        close = getattr(iterator, 'close', None)
        if callable(close):
            close()
    if not results:
        raise ValueError('no real samples loaded')
    if not all(torch.equal(before, after.detach()) for before, after in zip(initial, model.parameters())):
        raise RuntimeError('inspection unexpectedly modified model parameters')
    report = {
        'schema': 'cyclopeptide-real-chiral-inspection/v1', 'status': 'passed',
        'dataset': args.dataset, 'indexed_samples': len(dataset),
        'requested_samples': args.max_samples, 'checked_samples': len(results),
        'source_provenance': getattr(dataset, 'provenance', {}),
        'policy': vars(policy), 'seed': args.seed, 'model_hidden': args.hidden,
        'model_binding': model.get_extra_state(), 'torch_version': torch.__version__,
        'elapsed_seconds': round(time.monotonic() - started, 3), 'samples': results,
        'optimizer_steps': 0, 'model_parameters_unchanged': True, 'training_started': False,
        'scope': 'Bounded real-data conversion, two-path forward loss and backward only; no optimizer, full-corpus admission or prediction-quality claim.',
        'parent_id_scope': 'Inspection-only unique IDs; not an authenticated homology-aware split manifest.',
        'repair_scope': 'Explicit training endpoint-subset corruption, not blind inference.',
    }
    text = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + '\n'
    if args.output is not None:
        with args.output.open('x', encoding='utf8') as stream:
            stream.write(text)
    print(text, end='')
    return 0


def entrypoint(argv=None):
    try:
        return main(argv)
    except (ValueError, TypeError, OSError, RuntimeError, KeyError) as error:
        print(json.dumps({'status': 'failed', 'error_type': type(error).__name__,
                          'error': str(error), 'training_started': False}, ensure_ascii=False), file=sys.stderr)
        return 2


if __name__ == '__main__':
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
    raise SystemExit(entrypoint())
