"""Local synthetic archive fixtures only; no network, real acquisition or training."""
from __future__ import annotations
import gzip
import hashlib
import io
import json
from pathlib import Path
import tarfile
import tempfile
import unittest
from unittest.mock import patch
import zipfile
import torch
from cyclopeptide.data import (ArchiveLimits, ArchiveSpec, DataValidationError, IndexEntry,
    StructureIterableDataset, build_dataset, collate_complexes, make_dataloader,
    parse_pdb, prepare_source, read_author_index)


def atom(serial=1, name='CA', residue='ALA', chain='R', number=1, x=1.0,
         altloc='', insertion='', record='ATOM', element='C'):
    return (f'{record:<6}{serial:5d} {name:<4}{altloc:1}{residue:>3} {chain:1}'
            f'{number:4d}{insertion:1}   {x:8.3f}{2.0:8.3f}{3.0:8.3f}'
            f'{1.0:6.2f}{20.0:6.2f}          {element:>2}  \n')


def pdb(extra=False):
    text = atom() + atom(2, 'N', 'GLY', 'L', 7, insertion='A', element='N')
    if extra:
        text += atom(3, 'C', 'ACE', 'L', 8, record='HETATM')
    return (text + 'END\n').encode('ascii')


def tar_bytes(members, mode='w'):
    output = io.BytesIO()
    with tarfile.open(fileobj=output, mode=mode) as tar:
        for name, data in members:
            member = tarfile.TarInfo(name)
            member.size = len(data)
            tar.addfile(member, io.BytesIO(data))
    return output.getvalue()


class RealDataLoadingTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)

    def tearDown(self):
        self.temporary.cleanup()

    def receipt(self, archive, style='verified'):
        data = archive.read_bytes()
        md5 = hashlib.md5(data).hexdigest()
        row = dict(expected_bytes=len(data), expected_md5=md5,
                   local_path=str(archive.resolve()), status=style)
        if style == 'verified':
            row.update(official_size_match=True, official_md5_match=True,
                       final_disk_readback={'bytes': len(data), 'md5': md5})
        elif style == 'complete':
            row.update(actual_bytes=len(data), readback_verified_bytes=len(data),
                       stream_md5=md5, md5_readback=md5, exit_code=0)
        path = archive.with_suffix('.receipt.json')
        path.write_text(json.dumps(row), encoding='utf-8')
        return path, len(data), md5

    def archive(self, format='tar.gz', ids=('one', 'two'), compressed_pdb=False, members=None):
        suffix = '.pdb.gz' if compressed_pdb else '.pdb'
        members = members or [(f'structures/{sid}{suffix}', gzip.compress(pdb(i % 2 == 0))
                               if compressed_pdb else pdb(i % 2 == 0)) for i, sid in enumerate(ids)]
        path = self.root / ('input.tar.gz' if format == 'tar.gz' else 'input.zip')
        nested = ()
        if format == 'tar.gz':
            path.write_bytes(tar_bytes(members, 'w:gz'))
        else:
            with zipfile.ZipFile(path, 'w', compression=zipfile.ZIP_DEFLATED) as z:
                if format == 'zip-tar':
                    nested = ('bundle/structures.tar.00',)
                    z.writestr(nested[0], tar_bytes(members))
                else:
                    for name, data in members:
                        z.writestr(name, data)
        receipt, size, md5 = self.receipt(path)
        verified = prepare_source(path, receipt)
        spec = ArchiveSpec(verified, format, 'structures', suffix, nested)
        return spec, receipt, size, md5

    def dataset(self, spec, ids=('one', 'two'), **kwargs):
        entries = [IndexEntry(sid, 'R', 'L', False) for sid in ids]
        return StructureIterableDataset(spec, entries, source='fixture', split='train', **kwargs)

    def build_fixture_dataset(self, archive, receipt, name, split='train', **kwargs):
        # Named datasets retain real publisher pins. Only this unit fixture mocks
        # the preparation boundary, whose genuine hash checks are tested below.
        verified = prepare_source(archive, receipt)
        pins = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                for p in self.root.rglob('*.txt')}
        with patch('cyclopeptide.data.loading.prepare_source', return_value=verified), \
                patch.dict('cyclopeptide.data.loading._AUTHOR_INDEX_SHA256', pins):
            return build_dataset(self.root, name, split, receipt_path=receipt, **kwargs)

    def test_three_archive_formats_and_gzip_members(self):
        for format in ('tar.gz', 'zip', 'zip-tar'):
            with self.subTest(format=format):
                spec, _, _, _ = self.archive(format, compressed_pdb=format != 'tar.gz')
                samples = list(self.dataset(spec))
                self.assertEqual([s.sample_id for s in samples], ['one', 'two'])
                self.assertEqual(samples[0].peptide.residues[-1].name, 'ACE')
                self.assertEqual(samples[0].peptide.residues[0].insertion_code, 'A')
                self.assertIsNone(samples[0].chemistry_binding)
                self.assertEqual(len(samples[0].source_md5), 32)
                self.assertEqual(len(samples[0].pdb_sha256), 64)

    def test_real_padded_batch_and_original_identity(self):
        spec, _, _, _ = self.archive()
        batch = next(iter(make_dataloader(self.dataset(spec), batch_size=2)))
        self.assertEqual(batch['sample_ids'], ('one', 'two'))
        self.assertEqual(batch['peptide']['coordinates'].shape, (2, 2, 3))
        self.assertEqual(batch['peptide']['atom_mask'].tolist(), [[True, True], [True, False]])
        self.assertEqual(batch['peptide']['residue_indices'].tolist(), [[0, 1], [0, -1]])
        self.assertEqual(batch['peptide']['residue_tokens'][0, 1].item(), 0)
        self.assertEqual(batch['samples'][0].peptide.atoms[1].residue.record_type, 'HETATM')
        self.assertTrue(torch.isfinite(batch['peptide']['coordinates']).all())

    def test_author_indices_and_bad_rows(self):
        path = self.root / 'index.txt'
        for text in ('same R L 0\nsame R L 1\n', '../x R L 0\n', 'x R L 2\n',
                     'x R R 0\n', 'x R L\n', 'x R L 0\ny\n', ''):
            path.write_text(text)
            with self.subTest(text=text), self.assertRaises(DataValidationError):
                read_author_index(path)
        path.write_text('one\ntwo\n')
        with self.assertRaises(DataValidationError):
            read_author_index(path)
        entries, digest = read_author_index(path, receptor_chain='R', peptide_chain='L')
        self.assertEqual(len(entries), 2)
        self.assertEqual(len(digest), 64)
        path.write_text('one R L 0\ntwo R L 1\n')
        self.assertTrue(read_author_index(path)[0][1].nonstandard)
        with self.assertRaises(DataValidationError):
            read_author_index(path, receptor_chain='A')

    def test_streamed_index_exact_digest_and_limits(self):
        path = self.root / 'bounded-index.txt'
        raw = b'one R L 0\r\n\r\ntwo R L 1\n'
        path.write_bytes(raw)
        digest = hashlib.sha256(raw).hexdigest()
        entries, observed = read_author_index(path, expected_sha256=digest,
                                             max_index_bytes=len(raw), max_lines=3, max_line_bytes=11)
        self.assertEqual(observed, digest)
        self.assertEqual([e.sample_id for e in entries], ['one', 'two'])
        for options, error in (({'max_index_bytes': len(raw) - 1}, 'max_index_bytes'),
                               ({'max_lines': 2}, 'max_lines'),
                               ({'max_line_bytes': 10}, 'max_line_bytes'),
                               ({'max_index_bytes': 0}, 'positive')):
            with self.subTest(options=options), self.assertRaisesRegex(DataValidationError, error):
                read_author_index(path, **options)

    def test_split_filtering_does_not_admit_unlisted_or_test(self):
        base = self.root / 'pepbench'
        (base / 'metadata').mkdir(parents=True)
        archive = base / 'train_valid.tar.gz'
        archive.write_bytes(tar_bytes([(f'train_valid/pdbs/{sid}.pdb', pdb())
                                      for sid in ('train1', 'valid1', 'unlisted')], 'w:gz'))
        receipt, size, md5 = self.receipt(archive)
        (base / 'metadata/train-valid-train.txt').write_text('train1 R L 0\n')
        (base / 'metadata/train-valid-valid.txt').write_text('valid1 R L 0\n')
        (base / 'LNR.tar.gz').write_bytes(b'not an archive; test should never be opened')
        for split, expected in (('train', 'train1'), ('val', 'valid1')):
            dataset = self.build_fixture_dataset(archive, receipt, 'pepbench', split)
            self.assertEqual([s.sample_id for s in dataset], [expected])
        with self.assertRaises(DataValidationError):
            build_dataset(self.root, 'pepbench', 'test')
        (base / 'metadata/train-valid-valid.txt').write_text('train1 R L 0\n')
        with self.assertRaisesRegex(DataValidationError, 'overlap'):
            self.build_fixture_dataset(archive, receipt, 'pepbench')

    def test_cpcore_author_union_and_explicit_roles(self):
        base = self.root / 'lnr-training'
        raw = base / 'raw-unreviewed'
        raw.mkdir(parents=True)
        acquired = base / 'full-training/cpcore-direct-attempt2'
        (acquired / 'metadata-only-audit').mkdir(parents=True)
        archive = acquired / 'CPCore.zip'
        nested = tar_bytes([(f'CPCore_pdb/{sid}.pdb.gz', gzip.compress(pdb())) for sid in ('one', 'two')])
        with zipfile.ZipFile(archive, 'w') as z:
            z.writestr('CPCore/CPCore_pdb/CPCore_pdb.tar.00', nested)
        receipt, size, md5 = self.receipt(archive, 'complete')
        (raw / 'CPCore_train.txt').write_text('one\n')
        (raw / 'CPCore_valid.txt').write_text('two\n')
        (acquired / 'metadata-only-audit/CPCore_index.txt').write_text('one\ntwo\n')
        with self.assertRaisesRegex(DataValidationError, 'explicit'):
            build_dataset(self.root, 'cpcore')
        dataset = self.build_fixture_dataset(archive, receipt, 'cpcore', 'val', receptor_chain='R', peptide_chain='L')
        self.assertEqual([s.sample_id for s in dataset], ['two'])
        (acquired / 'metadata-only-audit/CPCore_index.txt').write_text('one\ntwo\nextra\n')
        with self.assertRaisesRegex(DataValidationError, 'union'):
            self.build_fixture_dataset(archive, receipt, 'cpcore', receptor_chain='R', peptide_chain='L')

    def test_incomplete_cpsea_rejected_before_index_or_archive_parse(self):
        with self.assertRaisesRegex(DataValidationError, 'incomplete'):
            build_dataset(self.root, 'cpsea')
        archive = self.root / 'CPSea.zip.part'
        archive.write_bytes(b'PK partial')
        receipt, _, _ = self.receipt(archive, 'incomplete')
        with patch('cyclopeptide.data.loading.read_author_index', side_effect=AssertionError('must not parse')):
            with self.assertRaisesRegex(DataValidationError, 'verified acquisition'):
                build_dataset(self.root, 'cpsea', archive=archive, receipt_path=receipt,
                              index_path=self.root / 'absent', archive_format='zip', structure_prefix='pdbs',
                              structure_suffix='.pdb', receptor_chain='R', peptide_chain='L')

    def test_receipt_integrity_and_stat_drift(self):
        spec, receipt, size, md5 = self.archive()
        path = spec.source.path
        cache = self.root / 'integrity.json'
        verified = prepare_source(path, receipt, integrity_cache=cache)
        self.assertTrue(cache.exists())
        with patch('cyclopeptide.data.archive.hashlib.md5', side_effect=AssertionError('do not rehash')):
            prepare_source(path, receipt, integrity_cache=cache).check()
        path.write_bytes(path.read_bytes() + b'x')
        with self.assertRaisesRegex(DataValidationError, 'drift'):
            verified.check()
        with self.assertRaisesRegex(DataValidationError, 'incomplete'):
            prepare_source(path, receipt, integrity_cache=cache)

    def test_full_downloader_terminal_receipt(self):
        spec, receipt, size, md5 = self.archive()
        archive = spec.source.path
        sha = hashlib.sha256(archive.read_bytes()).hexdigest()
        row = dict(status='archive_bytes_verified_in_place', accepted_path=str(archive.resolve()),
                   total_bytes=size, publisher_MD5=md5, candidate_bytes_written=size,
                   final_readback_bytes=size, candidate_stream_MD5=md5, final_MD5=md5,
                   candidate_stream_SHA256=sha, final_SHA256=sha, candidate_stat={'bytes': size},
                   exit_code=0)
        receipt.write_text(json.dumps(row))
        verified = prepare_source(archive, receipt, expected_bytes=size, expected_md5=md5)
        verified.check()
        self.assertEqual(verified.md5, md5)
        mutations = [
            {'status': 'downloading'}, {'status': 'complete'}, {'status': 'failed'},
            {'candidate_bytes_written': size - 1}, {'final_readback_bytes': size - 1},
            {'candidate_stat': {'bytes': size - 1}}, {'candidate_stat': {}},
            {'candidate_stream_MD5': '0' * 32}, {'final_MD5': '0' * 32},
            {'candidate_stream_SHA256': '0' * 64}, {'final_SHA256': 'invalid'},
            {'accepted_path': str(self.root / 'wrong.tar.gz')},
            {'exit_code': 1}, {'exit_code': False},
        ]
        for mutation in mutations:
            receipt.write_text(json.dumps({**row, **mutation}))
            with self.subTest(mutation=mutation), self.assertRaises(DataValidationError):
                prepare_source(archive, receipt, expected_bytes=size, expected_md5=md5)
        receipt.write_text(json.dumps({'exit_code': 0}))
        with self.assertRaises(DataValidationError):
            prepare_source(archive, receipt)
        receipt.write_text(json.dumps({**row, 'candidate_stream_SHA256': '0' * 64,
                                      'final_SHA256': '0' * 64}))
        with self.assertRaisesRegex(DataValidationError, 'current archive SHA256'):
            prepare_source(archive, receipt)

    def test_named_dataset_integrity_cannot_be_overridden(self):
        for name in ('pepbench', 'protfrag', 'cpcore', 'cpsea'):
            with self.subTest(name=name), self.assertRaisesRegex(DataValidationError, 'pinned'):
                build_dataset(self.root, name, receptor_chain='R', peptide_chain='L',
                              expected_bytes=12, expected_md5='0' * 32, archive='fake.zip',
                              index_path='fake.txt', receipt_path='fake.json', archive_format='zip',
                              structure_prefix='pdbs', structure_suffix='.pdb')

    def test_frozen_author_index_tampering_rejected(self):
        path = self.root / 'author.txt'
        path.write_text('one R L 0\n')
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        self.assertEqual(len(read_author_index(path, expected_sha256=digest)[0]), 1)
        path.write_text('two R L 0\n')
        with self.assertRaisesRegex(DataValidationError, 'SHA256'):
            read_author_index(path, expected_sha256=digest)

    def test_integrity_cache_never_overwrites_other_files(self):
        spec, receipt, _, _ = self.archive()
        existing = self.root / 'author.txt'
        original = b'one R L 0\n'
        existing.write_bytes(original)
        with self.assertRaisesRegex(DataValidationError, 'non-cache'):
            prepare_source(spec.source.path, receipt, integrity_cache=existing)
        self.assertEqual(existing.read_bytes(), original)
        with self.assertRaisesRegex(DataValidationError, 'author index'):
            build_dataset(self.root, 'pepbench', index_path=existing, integrity_cache=existing)
        self.assertEqual(existing.read_bytes(), original)

    def test_same_size_corruption_and_forged_status(self):
        spec, receipt, _, _ = self.archive()
        path = spec.source.path
        data = bytearray(path.read_bytes())
        data[-1] ^= 1
        path.write_bytes(data)
        with self.assertRaisesRegex(DataValidationError, 'MD5'):
            prepare_source(path, receipt)
        row = json.loads(receipt.read_text())
        row['status'] = 'downloaded'
        receipt.write_text(json.dumps(row))
        with self.assertRaisesRegex(DataValidationError, 'verified acquisition'):
            prepare_source(path, receipt)

    def test_unsafe_duplicate_missing_and_limits(self):
        for members in ([('../bad', b'x'), ('structures/one.pdb', pdb())],
                        [('structures/one.pdb', pdb()), ('structures/one.pdb', pdb())],
                        [('structures/other.pdb', pdb())]):
            spec, _, _, _ = self.archive(members=members)
            with self.subTest(members=[m[0] for m in members]), self.assertRaises(DataValidationError):
                list(self.dataset(spec, ('one',)))
        spec, _, _, _ = self.archive()
        limited = ArchiveSpec(spec.source, spec.format, spec.structure_prefix,
                              limits=ArchiveLimits(max_member_bytes=10))
        with self.assertRaisesRegex(DataValidationError, 'size limit'):
            list(self.dataset(limited))
        spec, _, _, _ = self.archive(compressed_pdb=True)
        limited = ArchiveSpec(spec.source, spec.format, spec.structure_prefix, '.pdb.gz',
                              limits=ArchiveLimits(max_pdb_bytes=20))
        with self.assertRaisesRegex(DataValidationError, 'decompressed'):
            list(self.dataset(limited))

    def test_oversized_extended_tar_header_rejected_before_decode(self):
        path = self.root / 'oversized.tar'
        info = tarfile.TarInfo('pax')
        info.type = tarfile.XHDTYPE
        info.size = 100 * 1024 * 1024
        # Deliberately no payload: rejection must precede tarfile reading it.
        path.write_bytes(info.tobuf())
        receipt, _, _ = self.receipt(path)
        spec = ArchiveSpec(prepare_source(path, receipt), 'tar', 'structures')
        with self.assertRaisesRegex(DataValidationError, 'before decoding'):
            list(self.dataset(spec, ('one',)))

    def test_archive_links_forbidden(self):
        for format in ('tar.gz', 'zip'):
            archive = self.root / f'links.{format}'
            if format == 'tar.gz':
                with tarfile.open(archive, 'w:gz') as tar:
                    link = tarfile.TarInfo('structures/one.pdb')
                    link.type = tarfile.SYMTYPE
                    link.linkname = '/etc/passwd'
                    tar.addfile(link)
            else:
                with zipfile.ZipFile(archive, 'w') as z:
                    link = zipfile.ZipInfo('structures/one.pdb')
                    link.create_system = 3
                    link.external_attr = 0o120777 << 16
                    z.writestr(link, '/etc/passwd')
            receipt, _, _ = self.receipt(archive)
            spec = ArchiveSpec(prepare_source(archive, receipt), format, 'structures')
            with self.subTest(format=format), self.assertRaisesRegex(DataValidationError, 'links/special'):
                list(self.dataset(spec, ('one',)))

    def test_invalid_coordinates_absent_chain_duplicate_atom(self):
        entry = IndexEntry('one', 'R', 'L')
        for data in (atom(x=float('nan')).encode() + atom(2, chain='L').encode(),
                     atom().encode(), pdb() + atom().encode(), b'ATOM  short\n'):
            with self.subTest(data=data[:50]), self.assertRaises(DataValidationError):
                parse_pdb(data, entry, source='fixture', split='train')
        with self.assertRaisesRegex(DataValidationError, 'max_bytes'):
            parse_pdb(pdb(), entry, source='fixture', split='train', max_bytes=3)

    def test_first_model_and_altloc_are_explicit(self):
        first = atom(x=1, altloc='A') + atom(x=2) + atom(2, chain='L', altloc='A')
        data = ('MODEL        7\n' + first + 'ENDMDL\nMODEL        8\n' +
                atom(x=99) + atom(2, chain='L', x=99) + 'ENDMDL\n').encode()
        sample = parse_pdb(data, IndexEntry('one', 'R', 'L'), source='fixture', split='train')
        self.assertEqual(sample.model, 7)
        self.assertEqual(sample.receptor.atoms[0].coordinates[0], 2)
        self.assertEqual(sample.peptide.atoms[0].altloc, 'A')
        with self.assertRaisesRegex(DataValidationError, 'no selected atoms'):
            parse_pdb((atom(altloc='B') + atom(2, chain='L')).encode(), IndexEntry('one', 'R', 'L'),
                      source='fixture', split='train')

    def test_seeded_buffer_shuffle_worker_partition_and_epoch(self):
        ids = tuple(f'id{i}' for i in range(12))
        spec, _, _, _ = self.archive(ids=ids)
        dataset = self.dataset(spec, ids, shuffle_buffer=4, seed=42)
        first = [s.sample_id for s in dataset]
        self.assertEqual(first, [s.sample_id for s in dataset])
        self.assertEqual(set(first), set(ids))
        self.assertNotEqual(first, list(ids))
        dataset.set_epoch(1)
        self.assertNotEqual(first, [s.sample_id for s in dataset])
        partitions = [set(s.sample_id for s in dataset.iter_worker(i, 3)) for i in range(3)]
        self.assertEqual(set.union(*partitions), set(ids))
        self.assertFalse(partitions[0] & partitions[1] or partitions[1] & partitions[2])
        batches = list(make_dataloader(dataset, batch_size=2, num_workers=2))
        observed = [sid for batch in batches for sid in batch['sample_ids']]
        self.assertEqual(len(observed), len(ids))
        self.assertEqual(set(observed), set(ids))
        with self.assertRaisesRegex(DataValidationError, 'persistent_workers'):
            make_dataloader(dataset, num_workers=2, persistent_workers=True)

    def test_transform_requires_explicit_custom_collate(self):
        spec, _, _, _ = self.archive()
        dataset = self.dataset(spec, transform=lambda sample: sample.sample_id)
        self.assertEqual(list(dataset), ['one', 'two'])
        with self.assertRaisesRegex(DataValidationError, 'custom collate'):
            next(iter(make_dataloader(dataset)))
        self.assertEqual(next(iter(make_dataloader(dataset, collate_fn=tuple))), ('one', 'two'))


if __name__ == '__main__':
    unittest.main()
