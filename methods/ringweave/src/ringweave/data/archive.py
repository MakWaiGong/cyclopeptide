"""Read-only, bounded archive streams with acquisition-receipt integrity binding.

Receipts are local evidence, not a digital signature. Preparation verifies the
current file's MD5 once. A user-selected JSON cache can reuse that result only
when receipt digest and device/inode/size/mtime/ctime still match. This detects
ordinary stat drift, not hostile privileged filesystem metadata forgery.
The user-selected cache itself must be trusted: it is not signed or tamper-proof.
"""
from __future__ import annotations
from dataclasses import dataclass
import gzip
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import re
import stat
import tarfile
import tempfile
import zipfile
from .records import DataValidationError

@dataclass(frozen=True)
class ArchiveLimits:
    max_members: int = 2000000
    max_member_bytes: int = 32 * 1024 * 1024
    max_pdb_bytes: int = 32 * 1024 * 1024
    max_nested_tar_bytes: int = 256 * 1024**3
    max_total_bytes: int = 512 * 1024**3


def safe_name(name: str) -> str:
    if not name or '\\' in name or '\x00' in name or name.startswith('/'):
        raise DataValidationError(f'unsafe archive path: {name!r}')
    parts = name.split('/')
    if '..' in parts or any(':' in x for x in parts):
        raise DataValidationError(f'unsafe archive path: {name!r}')
    normal = str(PurePosixPath(name))
    if normal in ('', '.'):
        raise DataValidationError(f'unsafe archive path: {name!r}')
    return normal


def file_identity(path):
    path = Path(path)
    if path.is_symlink() or not path.is_file():
        raise DataValidationError(f'source must be a regular non-symlink file: {path}')
    s = path.stat()
    return {'path': str(path.resolve()), 'size': s.st_size, 'mtime_ns': s.st_mtime_ns,
            'ctime_ns': s.st_ctime_ns, 'inode': s.st_ino, 'device': s.st_dev}


def bounded_read(stream, limit):
    data = stream.read(limit + 1)
    if len(data) > limit:
        raise DataValidationError(f'decompressed member exceeds {limit} bytes')
    return data


@dataclass(frozen=True)
class VerifiedSource:
    path: Path
    md5: str
    identity: dict
    receipt_sha256: str

    def check(self):
        if file_identity(self.path) != self.identity:
            raise DataValidationError('source stat drift since integrity preparation; prepare again')


def prepare_source(archive, receipt_path, *, expected_bytes=None, expected_md5=None,
                   integrity_cache=None) -> VerifiedSource:
    archive = Path(archive).absolute()
    with open(receipt_path, 'rb') as f:
        receipt_bytes = bounded_read(f, 16 * 1024 * 1024)
    expected_sha256 = None
    try:
        receipt = json.loads(receipt_bytes)
        row = receipt['files'][archive.name] if 'files' in receipt else receipt
        full_terminal = row.get('status') == 'archive_bytes_verified_in_place'
        if full_terminal:
            size = row['total_bytes']
            md5 = row['publisher_MD5'].lower()
            local_path = row.get('accepted_path')
        else:
            size = row['expected_bytes']
            md5 = row['expected_md5'].lower()
            local_path = row.get('local_path', row.get('absolute_path'))
        if not isinstance(size, int) or isinstance(size, bool) or size <= 0 or not re.fullmatch('[0-9a-f]{32}', md5):
            raise DataValidationError('invalid expected size/MD5 in receipt')
        if not local_path or Path(local_path).resolve() != archive.resolve():
            raise DataValidationError('receipt does not bind this archive path')
        if full_terminal:
            # Actual full downloader completion schema, not an exit-code alias.
            expected_sha256 = row.get('final_SHA256', '').lower()
            lengths = (row.get('candidate_bytes_written'), row.get('final_readback_bytes'),
                       row.get('candidate_stat', {}).get('bytes'))
            verified = (all(type(n) is int and n == size for n in lengths)
                        and row.get('candidate_stream_MD5', '').lower() == md5
                        and row.get('final_MD5', '').lower() == md5
                        and re.fullmatch('[0-9a-f]{64}', expected_sha256) is not None
                        and row.get('candidate_stream_SHA256', '').lower() == expected_sha256
                        and type(row.get('exit_code')) is int and row['exit_code'] == 0)
        elif row.get('status') == 'verified':
            readback = row.get('final_disk_readback', row.get('disk_readback', {}))
            verified = (row.get('official_size_match') is True and row.get('official_md5_match') is True
                        and readback.get('bytes') == size and readback.get('md5', '').lower() == md5)
        elif row.get('status') == 'complete':
            verified = (row.get('actual_bytes') == size and row.get('readback_verified_bytes') == size
                        and row.get('md5_readback', '').lower() == md5
                        and row.get('stream_md5', '').lower() == md5 and row.get('exit_code') == 0)
        else:
            verified = False
        if not verified:
            raise DataValidationError('archive lacks complete, MD5-verified acquisition/readback receipt')
    except (KeyError, TypeError, AttributeError, json.JSONDecodeError) as exc:
        raise DataValidationError('malformed acquisition receipt') from exc
    if expected_bytes is not None and size != expected_bytes:
        raise DataValidationError('receipt size differs from pinned dataset size')
    if expected_md5 is not None and md5 != expected_md5.lower():
        raise DataValidationError('receipt MD5 differs from pinned dataset MD5')
    identity = file_identity(archive)
    if identity['size'] != size:
        raise DataValidationError('incomplete archive or size drift; parsing refused')
    receipt_sha = hashlib.sha256(receipt_bytes).hexdigest()
    stamp = {'schema': 1, 'identity': identity, 'receipt_sha256': receipt_sha, 'md5': md5}
    cached = False
    if integrity_cache is not None:
        cache = Path(integrity_cache)
        if cache.resolve() in (archive.resolve(), Path(receipt_path).resolve()):
            raise DataValidationError('integrity cache may not overwrite archive or receipt')
        if cache.is_symlink():
            raise DataValidationError('integrity cache must not be a symlink')
        if cache.exists():
            if not cache.is_file():
                raise DataValidationError('integrity cache must be a regular JSON stamp file')
            try:
                with cache.open('rb') as f:
                    previous = json.loads(bounded_read(f, 65536))
                if (not isinstance(previous, dict) or previous.get('schema') != 1
                        or set(previous) != set(stamp) or not isinstance(previous.get('identity'), dict)
                        or set(previous['identity']) != set(identity)
                        or not isinstance(previous.get('md5'), str)
                        or not re.fullmatch('[0-9a-f]{32}', previous['md5'])
                        or not isinstance(previous.get('receipt_sha256'), str)
                        or not re.fullmatch('[0-9a-f]{64}', previous['receipt_sha256'])):
                    raise ValueError('not an integrity stamp')
                cached = previous == stamp
            except (ValueError, OSError) as exc:
                raise DataValidationError('refuse to overwrite existing non-cache file') from exc
    if not cached:
        digest = hashlib.md5()
        sha_digest = hashlib.sha256() if expected_sha256 is not None else None
        with archive.open('rb') as f:
            for chunk in iter(lambda: f.read(8 * 1024 * 1024), b''):
                digest.update(chunk)
                if sha_digest is not None:
                    sha_digest.update(chunk)
        if sha_digest is not None and sha_digest.hexdigest() != expected_sha256:
            raise DataValidationError('current archive SHA256 does not match verified receipt')
        if digest.hexdigest() != md5:
            raise DataValidationError('current archive MD5 does not match verified receipt')
        if file_identity(archive) != identity:
            raise DataValidationError('source changed during MD5 verification')
        if integrity_cache is not None:
            cache.parent.mkdir(parents=True, exist_ok=True)
            fd, temporary = tempfile.mkstemp(prefix=cache.name + '.', dir=cache.parent)
            try:
                with os.fdopen(fd, 'w') as f:
                    json.dump(stamp, f, sort_keys=True)
                os.replace(temporary, cache)
            finally:
                if os.path.exists(temporary):
                    os.unlink(temporary)
    return VerifiedSource(archive, md5, identity, receipt_sha)


@dataclass(frozen=True)
class ArchiveSpec:
    source: VerifiedSource
    format: str
    structure_prefix: str
    structure_suffix: str = '.pdb'
    nested_tar_members: tuple[str, ...] = ()
    limits: ArchiveLimits = ArchiveLimits()

    def __post_init__(self):
        if self.format not in ('tar', 'tar.gz', 'zip', 'zip-tar'):
            raise DataValidationError('archive format must be tar, tar.gz, zip, or zip-tar')
        safe_name(self.structure_prefix.rstrip('/'))
        if self.structure_suffix not in ('.pdb', '.pdb.gz'):
            raise DataValidationError('structure suffix must be .pdb or .pdb.gz')
        if self.format == 'zip-tar' and not self.nested_tar_members:
            raise DataValidationError('zip-tar requires exact nested_tar_members, never extension guessing')
        if len(set(self.nested_tar_members)) != len(self.nested_tar_members):
            raise DataValidationError('duplicate configured nested tar members')
        for name in self.nested_tar_members:
            safe_name(name)
        if any(v <= 0 for v in vars(self.limits).values()):
            raise DataValidationError('archive limits must be positive')

    def iter_selected(self, selected_ids, *, worker_id=0, num_workers=1):
        """Yield (ID, bytes, member). Missing/duplicate checks complete at exhaustion.

        Every worker scans one archive stream, but only decodes its disjoint ID
        partition. An early-stopped iterator is NOT a full archive validation.
        """
        self.source.check()
        wanted = {f'{self.structure_prefix.rstrip("/")}/{sid}{self.structure_suffix}':
                  (sid, i % num_workers == worker_id) for i, sid in enumerate(selected_ids)}
        if len(wanted) != len(selected_ids):
            raise DataValidationError('duplicate selected IDs')
        seen = set()
        counters = [0, 0]
        def inspect_member(name, size, kind, *, nested=False):
            normal = safe_name(name)
            counters[0] += 1
            counters[1] += size
            if counters[0] > self.limits.max_members or counters[1] > self.limits.max_total_bytes:
                raise DataValidationError('archive member count or declared decompression budget exceeded')
            if kind not in ('file', 'directory'):
                raise DataValidationError(f'links/special archive members forbidden: {name}')
            limit = self.limits.max_nested_tar_bytes if nested else self.limits.max_member_bytes
            if size < 0 or size > limit:
                raise DataValidationError(f'archive member size limit exceeded: {name}')
            return normal
        def select(name, stream_factory, display):
            if name not in wanted:
                return
            sid, owned = wanted[name]
            if sid in seen:
                raise DataValidationError(f'duplicate selected ID in archive: {sid}')
            seen.add(sid)
            if not owned:
                return
            with stream_factory() as f:
                data = bounded_read(f, self.limits.max_member_bytes)
            if self.structure_suffix == '.pdb.gz':
                with gzip.GzipFile(fileobj=io.BytesIO(data)) as f:
                    data = bounded_read(f, self.limits.max_pdb_bytes)
            elif len(data) > self.limits.max_pdb_bytes:
                raise DataValidationError('PDB exceeds decompressed byte budget')
            yield sid, data, display
        # tarfile normally decodes PAX/GNU long headers before yielding a
        # TarInfo. Bound those header allocations too, not just yielded files.
        limits = self.limits
        class BoundedTarInfo(tarfile.TarInfo):
            def _proc_member(info, tar):
                if info.type == tarfile.GNUTYPE_SPARSE:
                    raise DataValidationError('sparse tar members unsupported')
                extended = info.type in (tarfile.GNUTYPE_LONGNAME, tarfile.GNUTYPE_LONGLINK,
                                         tarfile.XHDTYPE, tarfile.XGLTYPE, tarfile.SOLARIS_XHDTYPE)
                bound = min(limits.max_member_bytes, 65536) if extended else limits.max_member_bytes
                if info.size < 0 or info.size > bound:
                    raise DataValidationError('tar header member size limit exceeded before decoding')
                if extended:
                    counters[0] += 1
                    counters[1] += info.size
                    if counters[0] > limits.max_members or counters[1] > limits.max_total_bytes:
                        raise DataValidationError('extended tar header budget exceeded')
                return super()._proc_member(tar)

        def walk_tar(stream, prefix=''):
            with tarfile.open(fileobj=stream, mode='r|*', tarinfo=BoundedTarInfo) as tar:
                for member in tar:
                    kind = 'directory' if member.isdir() else 'file' if member.isfile() else 'other'
                    name = inspect_member(member.name, member.size, kind)
                    if kind == 'file':
                        yield from select(name, lambda: tar.extractfile(member), prefix + name)
        try:
            if self.format in ('tar', 'tar.gz'):
                with self.source.path.open('rb') as f:
                    yield from walk_tar(f)
            else:
                with zipfile.ZipFile(self.source.path) as z:
                    members = z.infolist()
                    if len(members) > self.limits.max_members:
                        raise DataValidationError('ZIP member count limit exceeded')
                    names = set()
                    nested_seen = set()
                    # Validate the entire ZIP directory before opening selected streams.
                    for member in members:
                        mode = member.external_attr >> 16
                        kind = 'directory' if member.is_dir() else 'file'
                        if stat.S_ISLNK(mode) or (stat.S_IFMT(mode) not in (0, stat.S_IFREG, stat.S_IFDIR)):
                            kind = 'other'
                        name = inspect_member(member.filename, member.file_size, kind,
                                              nested=member.filename in self.nested_tar_members)
                        if name in names:
                            raise DataValidationError(f'duplicate ZIP member: {name}')
                        names.add(name)
                        if member.flag_bits & 1:
                            raise DataValidationError('encrypted ZIP members unsupported')
                    for member in members:
                        name = safe_name(member.filename)
                        if self.format == 'zip-tar' and name in self.nested_tar_members:
                            nested_seen.add(name)
                            with z.open(member) as f:
                                yield from walk_tar(f, name + '!')
                        elif self.format == 'zip' and not member.is_dir():
                            yield from select(name, lambda: z.open(member), name)
                    if nested_seen != set(self.nested_tar_members):
                        raise DataValidationError('configured nested tar members missing')
            missing = set(selected_ids) - seen
            if missing:
                raise DataValidationError(f'{len(missing)} selected IDs missing from archive: {sorted(missing)[:5]}')
            self.source.check()
        except (tarfile.TarError, zipfile.BadZipFile, EOFError, OSError) as exc:
            raise DataValidationError(f'archive read/decompression failed: {exc}') from exc
