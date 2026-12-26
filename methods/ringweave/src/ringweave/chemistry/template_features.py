"""Caller-declared annotations on an existing unit template.

The template remains the sole source of atoms, bonds and ports. These
annotations do not establish chemical identity, absolute stereochemistry,
source authenticity, reaction legality or model/checkpoint semantics.
Neither atom roles nor N-methylation are inferred from names or hydrogens.
"""

from dataclasses import dataclass
from typing import Optional, Tuple

from .expansion import UnitTemplate


_ROLES = frozenset(('backbone', 'sidechain', 'linker', 'terminal', 'unknown'))


def _text(value, label):
    if type(value) is not str or not value.strip():
        raise ValueError(f'{label} must be a nonempty string')


@dataclass(frozen=True)
class TemplateFeatures:
    """Immutable, potentially incomplete declarations for one template.

    ``source_version`` identifies the caller's annotation source/version; it
    is not independently authenticated. ``backbone_type`` is a declared label,
    or None when unknown. ``atom_roles`` and ``n_methylation`` are tuples of
    (atom name, value) pairs. Omitted atom roles are unknown. Each N-methyl
    value is exactly True, False or None (unknown) for that particular N.
    An undeclared N-methyl state is also unknown, never False.
    """

    template: UnitTemplate
    source_version: str
    backbone_type: Optional[str]
    atom_roles: Tuple[Tuple[str, str], ...] = ()
    n_methylation: Tuple[Tuple[str, Optional[bool]], ...] = ()

    def __post_init__(self):
        if type(self.template) is not UnitTemplate:
            raise ValueError('template must be an exact UnitTemplate')
        _text(self.source_version, 'source version')
        if self.backbone_type is not None:
            _text(self.backbone_type, 'backbone type')
        if type(self.atom_roles) is not tuple or type(self.n_methylation) is not tuple:
            raise ValueError('declarations must be tuples of pairs')

        atoms = {atom.name: atom for atom in self.template.atoms}
        roles = {}
        for pair in self.atom_roles:
            if type(pair) is not tuple or len(pair) != 2:
                raise ValueError('atom role must be a (name, role) tuple')
            name, role = pair
            _text(name, 'atom name')
            if type(role) is not str or role not in _ROLES:
                raise ValueError('invalid atom role')
            if name not in atoms or name in roles:
                raise ValueError('atom role references an unknown or duplicate atom')
            roles[name] = role

        nitrogen_names = set()
        for pair in self.n_methylation:
            if type(pair) is not tuple or len(pair) != 2:
                raise ValueError('N-methylation must be a (name, state) tuple')
            name, state = pair
            _text(name, 'N atom name')
            if name not in atoms or name in nitrogen_names:
                raise ValueError('N-methylation references an unknown or duplicate atom')
            if atoms[name].element != 'N' or roles.get(name) != 'backbone':
                raise ValueError('N-methylation requires a declared backbone nitrogen')
            if state is not None and type(state) is not bool:
                raise ValueError('N-methylation state must be True, False or None')
            nitrogen_names.add(name)

    @property
    def template_key(self):
        """The identity key used by the existing template expansion registry."""
        return (self.template.name, self.template.unit_stereochemistry)

    @property
    def ports(self):
        """Return the original template's port-to-atom pairs unchanged."""
        return self.template.ports

    def role_for(self, atom_name):
        """Return a declared role, or 'unknown' for an undeclared atom."""
        _text(atom_name, 'atom name')
        if atom_name not in {atom.name for atom in self.template.atoms}:
            raise ValueError('unknown template atom')
        return dict(self.atom_roles).get(atom_name, 'unknown')

    def n_methylation_for(self, atom_name):
        """Return the declared state for a specified backbone N, or None."""
        _text(atom_name, 'N atom name')
        atoms = {atom.name: atom for atom in self.template.atoms}
        if (atom_name not in atoms or atoms[atom_name].element != 'N' or
                self.role_for(atom_name) != 'backbone'):
            raise ValueError('specified atom must be a declared backbone nitrogen')
        return dict(self.n_methylation).get(atom_name)

    def require_complete(self, *, critical_atoms, relevant_nitrogens):
        """Require known declarations for explicitly caller-selected atoms.

        Both arguments must be tuples of distinct template atom names, and
        neither has an implicit default. Roles must be known for critical
        atoms; relevant nitrogens must be declared backbone N atoms with known
        N-methyl states. The caller alone determines the relevant scope: even
        successful checks do not establish chemistry or overall admission.
        """
        for names, label in ((critical_atoms, 'critical atoms'),
                             (relevant_nitrogens, 'relevant nitrogens')):
            if type(names) is not tuple:
                raise ValueError(f'{label} must be a tuple')
            seen = set()
            for name in names:
                _text(name, 'atom name')
                if name in seen:
                    raise ValueError(f'duplicate name in {label}')
                seen.add(name)
        for name in critical_atoms:
            if self.role_for(name) == 'unknown':
                raise ValueError(f'unknown role for critical atom {name!r}')
        for name in relevant_nitrogens:
            if self.n_methylation_for(name) is None:
                raise ValueError(f'unknown N-methylation for relevant N {name!r}')
