"""Immutable, torch-free slot identity for the joint discrete/coordinate flow.

The layout is a dimension/identity contract, not chemical admission.  In
particular, partial states are allowed to have inconsistent revealed choices;
the sampler must not silently project those choices to a valid molecule.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import re


LAYOUT_VERSION = 'joint-layout-v1'


@dataclass(frozen=True)
class JointLayout:
    max_residues: int
    min_residues: int
    residue_codes: tuple[str, ...]
    atom_keys: tuple[tuple[str, str], ...]
    catalog_sha256: str

    def __post_init__(self):
        if (type(self.min_residues) is not int or type(self.max_residues) is not int
                or not 1 <= self.min_residues <= self.max_residues):
            raise ValueError('explicit positive min_residues <= max_residues required')
        if (type(self.residue_codes) is not tuple or not self.residue_codes
                or any(type(code) is not str or not code or code.strip() != code
                       for code in self.residue_codes)
                or len(set(self.residue_codes)) != len(self.residue_codes)):
            raise ValueError('residue_codes must be a nonempty tuple of unique labels')
        if (type(self.atom_keys) is not tuple or not self.atom_keys
                or any(type(key) is not tuple or len(key) != 2
                       or key[0] not in self.residue_codes or type(key[1]) is not str
                       or not key[1] or key[1].strip() != key[1] for key in self.atom_keys)
                or len(set(self.atom_keys)) != len(self.atom_keys)):
            raise ValueError('atom_keys must be unique template-qualified (code, name) tuples')
        if {key[0] for key in self.atom_keys} != set(self.residue_codes):
            raise ValueError('every residue code must have explicit atom slots')
        if (type(self.catalog_sha256) is not str
                or re.fullmatch('[0-9a-f]{64}', self.catalog_sha256) is None):
            raise ValueError('catalog_sha256 must be a lowercase SHA-256 digest')

    @property
    def pad_token(self) -> int:
        return len(self.residue_codes)

    @property
    def residue_mask_token(self) -> int:
        return len(self.residue_codes) + 1

    @property
    def closure_choices(self) -> tuple[tuple[str, int, int], ...]:
        return (('HT', -1, -1),) + tuple(
            ('SS', i, j) for i in range(self.max_residues)
            for j in range(i + 1, self.max_residues))

    @property
    def closure_mask_token(self) -> int:
        return 1 + self.max_residues * (self.max_residues - 1) // 2

    @property
    def num_tokens(self) -> int:
        return self.max_residues + 1

    @property
    def num_atom_slots(self) -> int:
        return self.max_residues * len(self.atom_keys)

    def validate_tokens(self, tokens: tuple[int, ...], allow_mask: bool) -> None:
        """Validate domains; only complete endpoints must be chemically coherent.

        With ``allow_mask=True`` this deliberately does NOT check PAD suffixes,
        length or CYS closure compatibility, even when no MASK remains.  Invalid
        revealed combinations still have a well-defined continuous trajectory;
        ``decode_endpoint`` is responsible for rejecting the final molecule.
        """
        if type(allow_mask) is not bool:
            raise ValueError('allow_mask must be an explicit bool')
        if (type(tokens) is not tuple or len(tokens) != self.num_tokens
                or any(type(token) is not int for token in tokens)):
            raise ValueError('tokens must be an integer tuple of max_residues + 1 entries')
        residue_upper = self.residue_mask_token if allow_mask else self.pad_token
        closure_upper = self.closure_mask_token if allow_mask else self.closure_mask_token - 1
        if any(not 0 <= token <= residue_upper for token in tokens[:-1]):
            raise ValueError('residue token outside the permitted domain')
        if not 0 <= tokens[-1] <= closure_upper:
            raise ValueError('closure token outside the permitted domain')
        if allow_mask:
            return
        residues = tokens[:-1]
        length = residues.index(self.pad_token) if self.pad_token in residues else len(residues)
        if any(token != self.pad_token for token in residues[length:]):
            raise ValueError('PAD must be a continuous suffix')
        if not self.min_residues <= length <= self.max_residues:
            raise ValueError('endpoint length outside explicit min/max residue bounds')
        kind, first, second = self.closure_choices[tokens[-1]]
        if kind == 'SS':
            if second >= length:
                raise ValueError('SS endpoints must be within the active residue prefix')
            if any(self.residue_codes[residues[i]] != 'CYS' for i in (first, second)):
                raise ValueError('SS endpoints must both be CYS')

    def to_dict(self) -> dict:
        return dict(schema=LAYOUT_VERSION, max_residues=self.max_residues,
                    min_residues=self.min_residues, residue_codes=list(self.residue_codes),
                    atom_keys=[list(key) for key in self.atom_keys],
                    catalog_sha256=self.catalog_sha256)

    @classmethod
    def from_dict(cls, value: dict) -> JointLayout:
        fields = {'schema', 'max_residues', 'min_residues', 'residue_codes',
                  'atom_keys', 'catalog_sha256'}
        if type(value) is not dict or set(value) != fields or value['schema'] != LAYOUT_VERSION:
            raise ValueError('unsupported or incomplete joint-layout serialization')
        if (type(value['residue_codes']) is not list or type(value['atom_keys']) is not list
                or any(type(key) is not list for key in value['atom_keys'])):
            raise ValueError('serialized residue_codes and atom_keys must be JSON arrays')
        return cls(max_residues=value['max_residues'], min_residues=value['min_residues'],
                   residue_codes=tuple(value['residue_codes']),
                   atom_keys=tuple(tuple(key) for key in value['atom_keys']),
                   catalog_sha256=value['catalog_sha256'])

    def fingerprint(self) -> str:
        return hashlib.sha256(json.dumps(self.to_dict(), sort_keys=True,
                                         separators=(',', ':'), allow_nan=False).encode()).hexdigest()
