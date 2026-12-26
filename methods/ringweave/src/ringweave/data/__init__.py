"""Real, author-indexed structure loading, separate from chemical training truth.

Public convenience API: build_dataset, make_dataloader, collate_complexes.
Explicit container API: prepare_source -> ArchiveSpec -> StructureIterableDataset.
Supported containers are tar/tar.gz, flat zip, and zip holding explicitly named
complete tar streams (not arbitrary split-tar concatenation). No pickle is read.
"""
from .records import (AtomRecord, DataValidationError, ELEMENT_NAMES, ELEMENT_TOKENS,
                      IndexEntry, ParsedChain, ParsedComplex, ResidueIdentity,
                      RESIDUE_NAMES, RESIDUE_TOKENS)
from .archive import ArchiveLimits, ArchiveSpec, VerifiedSource, prepare_source
from .pdb import parse_pdb
from .loading import (StructureIterableDataset, build_dataset, collate_complexes,
                      make_dataloader, read_author_index)

__all__ = ['AtomRecord', 'DataValidationError', 'ELEMENT_NAMES', 'ELEMENT_TOKENS',
           'IndexEntry', 'ParsedChain', 'ParsedComplex', 'ResidueIdentity',
           'RESIDUE_NAMES', 'RESIDUE_TOKENS', 'ArchiveLimits', 'ArchiveSpec',
           'VerifiedSource', 'prepare_source', 'parse_pdb', 'StructureIterableDataset',
           'build_dataset', 'collate_complexes', 'make_dataloader', 'read_author_index']
