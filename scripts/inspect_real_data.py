"""Load bounded real-data batches; this is not a model-training command."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', required=True, choices=('pepbench', 'protfrag', 'cpcore', 'cpsea'))
    p.add_argument('--data-root', type=Path, default=Path(__file__).resolve().parents[1] / 'data/raw/acquired-20261223')
    p.add_argument('--split', default='train', choices=('train', 'val', 'valid'))
    p.add_argument('--batch-size', type=int, default=2)
    p.add_argument('--batches', type=int, default=2)
    p.add_argument('--num-workers', type=int, default=0)
    p.add_argument('--shuffle-buffer', type=int, default=0)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--epoch', type=int, default=0)
    p.add_argument('--receptor-chain')
    p.add_argument('--peptide-chain')
    p.add_argument('--integrity-cache', type=Path)
    p.add_argument('--archive', type=Path)
    p.add_argument('--index-path', type=Path)
    p.add_argument('--receipt-path', type=Path)
    p.add_argument('--archive-format')
    p.add_argument('--structure-prefix')
    p.add_argument('--structure-suffix')
    p.add_argument('--nested-tar-member', dest='nested_tar_members', action='append')
    p.add_argument('--expected-bytes', type=int)
    p.add_argument('--expected-md5')
    p.add_argument('--max-index-bytes', type=int)
    p.add_argument('--max-index-lines', type=int)
    p.add_argument('--max-index-line-bytes', type=int)
    p.add_argument('--output', type=Path, help='Write a new JSON report; refuse to overwrite an existing file.')
    return p


def main(argv=None):
    args = parser().parse_args(argv)
    if args.batches <= 0 or args.batch_size <= 0 or args.num_workers < 0:
        raise ValueError('batches/batch-size must be positive and num-workers nonnegative')
    if args.output is not None and args.output.exists():
        raise FileExistsError(f'report already exists: {args.output}')
    from cyclopeptide.data import build_dataset, make_dataloader
    import torch

    options = dict(receptor_chain=args.receptor_chain, peptide_chain=args.peptide_chain,
                   shuffle_buffer=args.shuffle_buffer, seed=args.seed)
    for name in ('integrity_cache', 'archive', 'index_path', 'receipt_path', 'archive_format',
                 'structure_prefix', 'structure_suffix', 'nested_tar_members',
                 'expected_bytes', 'expected_md5', 'max_index_bytes', 'max_index_lines',
                 'max_index_line_bytes'):
        value = getattr(args, name)
        if value is not None:
            options[name] = value
    started = time.monotonic()
    dataset = build_dataset(args.data_root, args.dataset, args.split, **options)
    dataset.set_epoch(args.epoch)
    loader = make_dataloader(dataset, batch_size=args.batch_size, num_workers=args.num_workers)
    summaries = []
    seen = set()
    iterator = iter(loader)
    try:
        for _ in range(args.batches):
            try:
                batch = next(iterator)
            except StopIteration:
                break
            ids = tuple(batch['sample_ids'])
            if len(batch['sources']) != len(ids) or len(batch['splits']) != len(ids) or len(batch['samples']) != len(ids):
                raise ValueError('batch identity metadata lengths differ')
            if any(sample_id in seen for sample_id in ids) or len(set(ids)) != len(ids):
                raise ValueError('duplicate sample ID in inspected batches')
            seen.update(ids)
            summary = {'sample_ids': ids, 'sources': batch['sources'], 'splits': batch['splits']}
            for role in ('receptor', 'peptide'):
                features = batch[role]
                xyz, mask = features['coordinates'], features['atom_mask']
                if xyz.ndim != 3 or xyz.shape[0] != len(ids) or xyz.shape[-1] != 3 or tuple(mask.shape) != tuple(xyz.shape[:2]):
                    raise ValueError(f'{role}: invalid padded coordinate/mask shape')
                if mask.dtype != torch.bool or not torch.isfinite(xyz).all().item():
                    raise ValueError(f'{role}: invalid mask or nonfinite coordinate')
                if (mask.sum(dim=1) == 0).any().item():
                    raise ValueError(f'{role}: empty selected chain')
                indices = features['residue_indices']
                if indices.shape != mask.shape or indices.dtype != torch.long:
                    raise ValueError(f'{role}: invalid residue index shape/dtype')
                if (indices[mask] < 0).any().item() or (indices[~mask] != -1).any().item():
                    raise ValueError(f'{role}: invalid residue/padding indices')
                summary[role] = {
                    'coordinates_shape': list(xyz.shape),
                    'atom_counts': mask.sum(dim=1).tolist(),
                    'first_atom_coordinates': [xyz[i][mask[i]][0].tolist() for i in range(len(ids))],
                    'coordinate_dtype': str(xyz.dtype),
                }
            summaries.append(summary)
    finally:
        # PyTorch iterators do not expose a public close/context-manager API.
        # Explicitly release multiprocessing workers when only a prefix is inspected.
        shutdown = getattr(iterator, '_shutdown_workers', None)
        if callable(shutdown):
            shutdown()
        del iterator
    if not summaries:
        raise ValueError('no batches loaded')
    report = {
        'schema': 'cyclopeptide-real-data-inspection/v1', 'dataset': args.dataset,
        'split': getattr(dataset, 'split', args.split), 'requested_split': args.split,
        'provenance': getattr(dataset, 'provenance', {}), 'torch_version': torch.__version__,
        'indexed_samples': len(dataset),
        'requested_batches': args.batches, 'loaded_batches': len(summaries),
        'loaded_samples': len(seen), 'num_workers': args.num_workers,
        'shuffle_buffer': args.shuffle_buffer, 'seed': args.seed, 'epoch': args.epoch,
        'elapsed_seconds': round(time.monotonic() - started, 3), 'batches': summaries,
        'scope': 'Only these real-data batches were parsed and collated; not a full-corpus semantic audit.',
        'training_started': False, 'bonds_or_stereo_inferred': False,
    }
    text = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + '\n'
    if args.output is not None:
        with args.output.open('x', encoding='utf8') as output:
            output.write(text)
    print(text, end='')
    return 0


if __name__ == '__main__':
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
    try:
        raise SystemExit(main())
    except (ValueError, OSError, RuntimeError) as error:
        print(json.dumps({'status': 'failed', 'error_type': type(error).__name__,
                          'error': str(error), 'training_started': False}, ensure_ascii=False), file=sys.stderr)
        raise SystemExit(2)
