"""Author-split iterable datasets and real padded PyTorch batches.

Shuffle is bounded-buffer, not a global permutation. Workers scan independent
streams and own index-position modulo worker count; samples never overlap.
Memory holds only the author index, one decoded PDB, the shuffle buffer, and
prefetched batches. All archive/missing-ID checks require exhausting an epoch.
Call set_epoch before creating a new iterator; persistent_workers is disabled
so worker copies cannot silently retain a stale epoch. These observed structures
are NOT PairedChiralSample or cyclic/stereochemical training truth.
"""
from __future__ import annotations
import hashlib
from pathlib import Path
import random
import re
import torch
from torch.utils.data import DataLoader, IterableDataset, get_worker_info
from .archive import ArchiveLimits, ArchiveSpec, prepare_source
from .pdb import parse_pdb
from .records import DataValidationError, ELEMENT_TOKENS, IndexEntry, ParsedComplex, RESIDUE_TOKENS

_ID = re.compile(r'^[A-Za-z0-9][A-Za-z0-9_.-]*$')
# Digests frozen in acquisition metadata; copying an index does not make it author truth.
_AUTHOR_INDEX_SHA256 = {
    'train-valid-train.txt': 'e9cb6640d640928d5aad5a46ea3721aab78ef293a72fc8e1cd948117b7c64fa5',
    'train-valid-valid.txt': '902a45847462a7fa42fcddc0273fe8dca91562a4e940289b9295261aea2485d2',
    'ProtFrag-all.txt': '95df491b6ca2ffc4c112f6c967442398ac9c86bce18bdcad977667c64d68066c',
    'CPCore_train.txt': '4dfca5e8d531dd2aeea6115fd4a93ea725c46c19f0db1ec316d86982d1550d9e',
    'CPCore_valid.txt': '37a7b1ac8cc8112d0949c2ac33eae2f3404902399b233deac5c5c32dd7c44b6e',
    'CPCore_index.txt': '2c95588febc5b54242efbfa6b84d0d48196de725e2b6f9fe73cd831b68275de6',
}


def read_author_index(path, *, receptor_chain=None, peptide_chain=None, expected_sha256=None,
                      max_index_bytes=512 * 1024 * 1024, max_lines=5000000, max_line_bytes=4096):
    """Read bounded UTF-8 rows and hash exact bytes, including newline encoding.

    Text is streamed; the lightweight parsed ID/chain index still lives in memory.
    Limits cover physical lines (including blanks), total bytes, and each line.
    No records are returned until the frozen author digest has been checked.
    """
    if any(type(limit) is not int or limit <= 0 for limit in
           (max_index_bytes, max_lines, max_line_bytes)):
        raise DataValidationError('index byte/line/count limits must be positive integers')
    entries = []
    seen = set()
    schema = None
    digest = hashlib.sha256()
    total_bytes = 0
    lineno = 0
    with open(path, 'rb') as f:
        while True:
            raw = f.readline(max_line_bytes + 1)
            if not raw:
                break
            lineno += 1
            total_bytes += len(raw)
            if len(raw) > max_line_bytes:
                raise DataValidationError(f'index line {lineno} exceeds max_line_bytes')
            if lineno > max_lines:
                raise DataValidationError('index exceeds max_lines')
            if total_bytes > max_index_bytes:
                raise DataValidationError('index exceeds max_index_bytes')
            digest.update(raw)
            try:
                line = raw.decode('utf-8')
            except UnicodeDecodeError as exc:
                raise DataValidationError(f'index line {lineno} is not UTF-8 text') from exc
            if not line.strip():
                continue
            fields = line.split()
            if len(fields) not in (1, 4) or (schema is not None and len(fields) != schema):
                raise DataValidationError(f'index line {lineno}: expected consistent 1 or 4 fields')
            schema = len(fields)
            sid = fields[0]
            if len(sid) > 240 or not _ID.fullmatch(sid) or '..' in sid or sid in seen:
                raise DataValidationError(f'unsafe/duplicate sample ID at index line {lineno}: {sid!r}')
            seen.add(sid)
            if schema == 4:
                _, receptor, peptide, flag = fields
                if flag not in ('0', '1'):
                    raise DataValidationError(f'invalid nonstandard flag at index line {lineno}')
                if receptor_chain is not None and receptor_chain != receptor:
                    raise DataValidationError('chain override conflicts with author index')
                if peptide_chain is not None and peptide_chain != peptide:
                    raise DataValidationError('chain override conflicts with author index')
                nonstandard = flag == '1'
            else:
                receptor, peptide = receptor_chain, peptide_chain
                nonstandard = None
            if not isinstance(receptor, str) or not isinstance(peptide, str) or any(
                    len(c) != 1 or c.isspace() for c in (receptor, peptide)) or receptor == peptide:
                raise DataValidationError(f'index line {lineno}: explicit distinct receptor/peptide chains required')
            entries.append(IndexEntry(sid, receptor, peptide, nonstandard))
    digest = digest.hexdigest()
    if expected_sha256 is not None and digest != expected_sha256:
        raise DataValidationError('author index SHA256 differs from frozen acquisition evidence')
    if not entries:
        raise DataValidationError('empty author index')
    return tuple(entries), digest


class StructureIterableDataset(IterableDataset):
    def __init__(self, archive: ArchiveSpec, entries, *, source, split, shuffle_buffer=0,
                 seed=0, transform=None, index_path=None, index_sha256=''):
        super().__init__()
        if split not in ('train', 'val', 'augmentation'):
            raise DataValidationError('only train/val/augmentation; test is never implicitly admitted')
        if not isinstance(shuffle_buffer, int) or shuffle_buffer < 0:
            raise DataValidationError('shuffle_buffer must be a nonnegative integer')
        self.archive = archive
        self.entries = tuple(entries)
        if not self.entries or len({e.sample_id for e in self.entries}) != len(self.entries):
            raise DataValidationError('entries must be nonempty and unique')
        for entry in self.entries:
            if not _ID.fullmatch(entry.sample_id) or '..' in entry.sample_id:
                raise DataValidationError('unsafe selected ID')
        self.source = source
        self.split = split
        self.shuffle_buffer = shuffle_buffer
        self.seed = int(seed)
        self.epoch = 0
        self.transform = transform
        self.index_path = str(index_path) if index_path is not None else None
        self.index_sha256 = index_sha256
        self.provenance = {'archive': str(archive.source.path), 'source_md5': archive.source.md5,
                           'receipt_sha256': archive.source.receipt_sha256,
                           'index_path': self.index_path, 'index_sha256': index_sha256,
                           'source': source, 'split': split,
                           'shuffle': 'bounded-buffer, per-worker; not global shuffle',
                           'training_truth': 'unbound; no inferred bonds/cyclicity/stereochemistry'}

    def __len__(self):
        return len(self.entries)

    def set_epoch(self, epoch):
        if not isinstance(epoch, int) or epoch < 0:
            raise DataValidationError('epoch must be a nonnegative integer')
        self.epoch = epoch

    def iter_worker(self, worker_id=0, num_workers=1):
        if num_workers < 1 or not 0 <= worker_id < num_workers:
            raise DataValidationError('invalid worker partition')
        entries = {entry.sample_id: entry for entry in self.entries}
        rng = random.Random(self.seed + 1000003 * self.epoch + 9176 * worker_id)
        buffer = []
        def emit(sample):
            return self.transform(sample) if self.transform is not None else sample
        for sid, data, member in self.archive.iter_selected(tuple(entries), worker_id=worker_id,
                                                           num_workers=num_workers):
            try:
                sample = parse_pdb(data, entries[sid], source=self.source, split=self.split,
                                   archive_member=member, source_md5=self.archive.source.md5,
                                   max_bytes=self.archive.limits.max_pdb_bytes)
            except DataValidationError as exc:
                raise DataValidationError(f'{self.source}/{self.split}/{sid}: {exc}') from exc
            if self.shuffle_buffer <= 1:
                yield emit(sample)
            elif len(buffer) < self.shuffle_buffer:
                buffer.append(sample)
            else:
                position = rng.randrange(len(buffer))
                old, buffer[position] = buffer[position], sample
                yield emit(old)
        rng.shuffle(buffer)
        for sample in buffer:
            yield emit(sample)

    def __iter__(self):
        info = get_worker_info()
        yield from self.iter_worker(info.id if info else 0, info.num_workers if info else 1)


def collate_complexes(samples):
    """Pad atoms separately for receptor/peptide; residue/atom originals stay in samples."""
    samples = tuple(samples)
    if not samples or not all(isinstance(sample, ParsedComplex) for sample in samples):
        raise DataValidationError('collate_complexes expects ParsedComplex; pass custom collate_fn for transforms')
    def pad(which):
        chains = [getattr(sample, which) for sample in samples]
        width = max(len(chain.atoms) for chain in chains)
        shape = (len(chains), width)
        xyz = torch.zeros((*shape, 3), dtype=torch.float32)
        mask = torch.zeros(shape, dtype=torch.bool)
        residues = torch.zeros(shape, dtype=torch.long)
        elements = torch.zeros(shape, dtype=torch.long)
        indices = torch.full(shape, -1, dtype=torch.long)
        for i, chain in enumerate(chains):
            n = len(chain.atoms)
            xyz[i, :n] = torch.tensor([atom.coordinates for atom in chain.atoms], dtype=torch.float32)
            mask[i, :n] = True
            residues[i, :n] = torch.tensor([RESIDUE_TOKENS.get(atom.residue.name, 0) for atom in chain.atoms])
            elements[i, :n] = torch.tensor([ELEMENT_TOKENS.get(atom.element, 0) for atom in chain.atoms])
            indices[i, :n] = torch.tensor(chain.atom_residue_indices)
        if not torch.isfinite(xyz).all():
            raise DataValidationError('coordinate overflow after float32 collation')
        return {'coordinates': xyz, 'atom_mask': mask, 'residue_tokens': residues,
                'element_tokens': elements, 'residue_indices': indices}
    return {'sample_ids': tuple(s.sample_id for s in samples),
            'sources': tuple(s.source for s in samples), 'splits': tuple(s.split for s in samples),
            'samples': samples, 'receptor': pad('receptor'), 'peptide': pad('peptide')}


def make_dataloader(dataset, batch_size=2, num_workers=0, **kwargs):
    if kwargs.get('shuffle') or kwargs.get('sampler') is not None or kwargs.get('batch_sampler') is not None:
        raise DataValidationError('iterable data uses shuffle_buffer and fixed worker partitions, not a sampler')
    if kwargs.get('persistent_workers'):
        raise DataValidationError('persistent_workers unsupported: call set_epoch then recreate worker iterator')
    kwargs.pop('shuffle', None)
    return DataLoader(dataset, batch_size=batch_size, num_workers=num_workers,
                      collate_fn=kwargs.pop('collate_fn', collate_complexes), **kwargs)


def build_dataset(data_root, dataset, split='train', *, receptor_chain=None, peptide_chain=None,
                  shuffle_buffer=0, seed=0, transform=None, archive=None, index_path=None,
                  receipt_path=None, archive_format=None, structure_prefix=None,
                  structure_suffix=None, nested_tar_members=None, expected_bytes=None,
                  expected_md5=None, integrity_cache=None, limits=None,
                  max_index_bytes=512 * 1024 * 1024, max_index_lines=5000000,
                  max_index_line_bytes=4096):
    """Build only author-selected training/validation data, never LNR/test.

    CPCore and CPSea require caller-supplied chain roles. CPSea additionally
    requires explicit complete archive, index, receipt and container layout;
    its incomplete local download has never been validated by this loader.
    integrity_cache is a JSON FILE; use one distinct path per source archive.
    Explicit custom indices are caller-selected scopes, not asserted author splits.
    Index text is streamed within explicit byte/line/count limits; entries stay in RAM.
    """
    root = Path(data_root)
    dataset = dataset.lower()
    split = {'valid': 'val', 'validation': 'val'}.get(split, split)
    if split not in ('train', 'val'):
        raise DataValidationError('only explicit train/val splits allowed; LNR/test excluded')
    defaults = {}
    other_index = None
    membership_index = None
    custom_index = index_path is not None
    if dataset == 'pepbench':
        base = root / 'pepbench'
        defaults = dict(archive=base / 'train_valid.tar.gz', receipt_path=base / 'status.json',
                        index_path=base / 'metadata' / f'train-valid-{"train" if split == "train" else "valid"}.txt',
                        archive_format='tar.gz', structure_prefix='train_valid/pdbs', structure_suffix='.pdb',
                        expected_bytes=192609821, expected_md5='d385c7163c283e222fa5a6ff43c2b530')
        other_index = base / 'metadata' / f'train-valid-{"valid" if split == "train" else "train"}.txt'
    elif dataset == 'protfrag':
        if split != 'train':
            raise DataValidationError('ProtFrag author all index is augmentation only, not a validation split')
        base = root / 'pepbench'
        defaults = dict(archive=base / 'ProtFrag.tar.gz', receipt_path=base / 'status.json',
                        index_path=base / 'metadata/ProtFrag-all.txt', archive_format='tar.gz',
                        structure_prefix='ProtFrag/pdbs', structure_suffix='.pdb',
                        expected_bytes=1670340143, expected_md5='8d7203a8610f26b26c95e02390879f1b')
        split = 'augmentation'
    elif dataset == 'cpcore':
        base = root / 'lnr-training'
        acquired = base / 'full-training/cpcore-direct-attempt2'
        defaults = dict(archive=acquired / 'CPCore.zip', receipt_path=acquired / 'status.json',
                        index_path=base / 'raw-unreviewed' / f'CPCore_{"train" if split == "train" else "valid"}.txt',
                        archive_format='zip-tar', structure_prefix='CPCore_pdb', structure_suffix='.pdb.gz',
                        nested_tar_members=('CPCore/CPCore_pdb/CPCore_pdb.tar.00',),
                        expected_bytes=2714020952, expected_md5='07edf6be59ee7ef2f684f970071d8f99')
        other_index = base / 'raw-unreviewed' / f'CPCore_{"valid" if split == "train" else "train"}.txt'
        membership_index = acquired / 'metadata-only-audit/CPCore_index.txt'
    elif dataset == 'cpsea':
        if any(x is None for x in (archive, index_path, receipt_path, archive_format,
                                   structure_prefix, structure_suffix)):
            raise DataValidationError('CPSea incomplete/unverified locally: explicit complete archive, index, receipt and layout required')
        defaults = dict(expected_bytes=91804868423, expected_md5='18d60b3eddfaca52644df0b55507247c')
    else:
        raise DataValidationError(f'unsupported dataset: {dataset}')
    if dataset in ('cpcore', 'cpsea') and (receptor_chain is None or peptide_chain is None):
        raise DataValidationError('CPCore/CPSea chain roles require explicit receptor_chain and peptide_chain (author convention R/L; never infer by length)')
    if ((expected_bytes is not None and expected_bytes != defaults['expected_bytes'])
            or (expected_md5 is not None and expected_md5.lower() != defaults['expected_md5'])):
        raise DataValidationError('named dataset integrity is pinned; use the explicit low-level archive API for fixtures/custom datasets')
    supplied = dict(archive=archive, index_path=index_path, receipt_path=receipt_path,
                    archive_format=archive_format, structure_prefix=structure_prefix,
                    structure_suffix=structure_suffix, nested_tar_members=nested_tar_members,
                    expected_bytes=expected_bytes, expected_md5=expected_md5)
    config = {**defaults, **{k: v for k, v in supplied.items() if v is not None}}
    if integrity_cache is not None:
        protected = [config['index_path'], other_index, membership_index]
        if Path(integrity_cache).resolve() in {Path(p).resolve() for p in protected if p is not None}:
            raise DataValidationError('integrity cache may not overwrite any author index')
    # Verify acquisition before parsing index or archive content (especially CPSea).
    verified = prepare_source(config['archive'], config['receipt_path'],
                              expected_bytes=config['expected_bytes'], expected_md5=config['expected_md5'],
                              integrity_cache=integrity_cache)
    index_limits = dict(max_index_bytes=max_index_bytes, max_lines=max_index_lines,
                        max_line_bytes=max_index_line_bytes)
    entries, digest = read_author_index(config['index_path'], receptor_chain=receptor_chain,
                                        peptide_chain=peptide_chain,
                                        expected_sha256=None if custom_index else _AUTHOR_INDEX_SHA256[Path(config['index_path']).name],
                                        **index_limits)
    ids = {e.sample_id for e in entries}
    if not custom_index and other_index is not None:
        others, _ = read_author_index(other_index, receptor_chain=receptor_chain, peptide_chain=peptide_chain,
                                     expected_sha256=_AUTHOR_INDEX_SHA256[other_index.name], **index_limits)
        other_ids = {e.sample_id for e in others}
        if ids & other_ids:
            raise DataValidationError('author train/validation indices overlap')
        if membership_index is not None:
            members, _ = read_author_index(membership_index, receptor_chain=receptor_chain, peptide_chain=peptide_chain,
                                          expected_sha256=_AUTHOR_INDEX_SHA256[membership_index.name], **index_limits)
            if ids | other_ids != {e.sample_id for e in members}:
                raise DataValidationError('author split union differs from CPCore published index')
    spec = ArchiveSpec(verified, config['archive_format'], config['structure_prefix'],
                       config['structure_suffix'], tuple(config.get('nested_tar_members', ())),
                       limits if limits is not None else ArchiveLimits())
    result = StructureIterableDataset(spec, entries, source=dataset, split=split,
                                      shuffle_buffer=shuffle_buffer, seed=seed, transform=transform,
                                      index_path=config['index_path'], index_sha256=digest)
    result.provenance['split_selection'] = 'explicit-custom-index' if custom_index else 'author-index'
    return result
