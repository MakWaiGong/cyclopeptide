"""Immutable snapshots of caller-declared chiral tensor encodings.

These declarations are not authenticated encoders or a security boundary.
Matching declarations do not prove that tensors were actually encoded with
them, that coordinate units are correct, or that data provenance is sound.
Callers must trust their callbacks and must not mutate inputs concurrently.
"""

from dataclasses import dataclass


_VOCABULARY_NAMES = ('atoms', 'bonds', 'target_elements', 'target_residues')
_BOND_ORDERS = (1, 1.5, 2, 3)


@dataclass(frozen=True, slots=True, init=False)
class ChiralEncodingBinding:
    """A complete, independently snapshotted declaration, not provenance proof.

    ``vocabularies`` stores (name, sorted (label, index) pairs) in the fixed
    order atoms, bonds, target_elements, target_residues. ``bond_categories``
    stores sorted (numeric order, label) pairs. Equal integral int/float bond
    orders are normalized identically, as for ordinary dict and model bindings.
    All public fields contain immutable built-in values; no input dict is kept.

    This validates declaration structure, not model vocabulary upper bounds,
    actual tensor encodings, physical units, or data origin. In particular a
    caller can supply false declarations; trust callbacks and avoid concurrent
    use or mutation. It is not a defense against deliberately modified objects.
    """

    coordinate_unit: str
    vocabularies: tuple
    bond_categories: tuple

    def __init__(self, *, coordinate_unit, vocabularies, bond_categories):
        if type(coordinate_unit) is not str or not coordinate_unit.strip():
            raise ValueError('coordinate_unit must be a nonblank string')
        if (type(vocabularies) is not dict or
                any(type(name) is not str for name in vocabularies) or
                set(vocabularies) != set(_VOCABULARY_NAMES)):
            raise ValueError('vocabularies must contain the four named mappings')

        normalized_vocabularies = []
        for name in _VOCABULARY_NAMES:
            mapping = vocabularies[name]
            if type(mapping) is not dict or not mapping:
                raise ValueError(f'{name} vocabulary must be a nonempty dict')
            if any(type(label) is not str or not label.strip() for label in mapping):
                raise ValueError(f'{name} vocabulary keys must be nonblank strings')
            if any(type(index) is not int or index < 0 for index in mapping.values()):
                raise ValueError(f'{name} vocabulary indices must be nonnegative integers')
            if len(set(mapping.values())) != len(mapping):
                raise ValueError(f'{name} vocabulary indices must be unique')
            normalized_vocabularies.append((name, tuple(sorted(mapping.items()))))

        if type(bond_categories) is not dict or not bond_categories:
            raise ValueError('bond_categories must be a nonempty dict')
        if any(type(order) not in (int, float) or order not in _BOND_ORDERS or
               type(category) is not str or not category.strip() or
               category not in vocabularies['bonds']
               for order, category in bond_categories.items()):
            raise ValueError('bond_categories must map supported orders to bond vocabulary labels')
        if len(set(bond_categories.values())) != len(bond_categories):
            raise ValueError('bond_categories labels must be unique')
        normalized_bonds = tuple(sorted(
            (int(order) if order != 1.5 else 1.5, category)
            for order, category in bond_categories.items()))

        object.__setattr__(self, 'coordinate_unit', coordinate_unit)
        object.__setattr__(self, 'vocabularies', tuple(normalized_vocabularies))
        object.__setattr__(self, 'bond_categories', normalized_bonds)


def _snapshot_encoding_binding(binding):
    """Revalidate and copy a binding, including potentially malformed state.

    Ordinary frozen instances are deeply immutable, but deserialization or
    bypassing the constructor can produce malformed fields. Reject non-tuple
    structure and duplicate keys before reconstructing any dict so they cannot
    collapse silently. The constructor then performs the declaration checks.
    """
    if type(binding) is not ChiralEncodingBinding:
        raise TypeError('sample encoding_binding must be a ChiralEncodingBinding')
    try:
        unit = binding.coordinate_unit
        vocabulary_rows = binding.vocabularies
        bond_rows = binding.bond_categories
    except AttributeError:
        raise ValueError('sample encoding_binding has incomplete fields') from None

    if type(vocabulary_rows) is not tuple or len(vocabulary_rows) != len(_VOCABULARY_NAMES):
        raise ValueError('sample encoding_binding has invalid vocabulary rows')
    vocabularies = {}
    for expected_name, row in zip(_VOCABULARY_NAMES, vocabulary_rows):
        if type(row) is not tuple or len(row) != 2:
            raise ValueError('sample encoding_binding has invalid vocabulary row')
        name, entries = row
        if type(name) is not str or name != expected_name or type(entries) is not tuple:
            raise ValueError('sample encoding_binding has invalid vocabulary order or entries')
        mapping = {}
        for entry in entries:
            if type(entry) is not tuple or len(entry) != 2 or type(entry[0]) is not str:
                raise ValueError('sample encoding_binding has invalid vocabulary entry')
            label, index = entry
            if label in mapping:
                raise ValueError('sample encoding_binding has duplicate vocabulary labels')
            mapping[label] = index
        vocabularies[name] = mapping

    if type(bond_rows) is not tuple:
        raise ValueError('sample encoding_binding has invalid bond category rows')
    bond_categories = {}
    for row in bond_rows:
        if (type(row) is not tuple or len(row) != 2 or
                type(row[0]) not in (int, float)):
            raise ValueError('sample encoding_binding has invalid bond category entry')
        order, category = row
        if order in bond_categories:
            raise ValueError('sample encoding_binding has duplicate bond orders')
        bond_categories[order] = category

    snapshot = ChiralEncodingBinding(coordinate_unit=unit, vocabularies=vocabularies,
                                     bond_categories=bond_categories)
    if snapshot.vocabularies != vocabulary_rows or snapshot.bond_categories != bond_rows:
        raise ValueError('sample encoding_binding is not in canonical order')
    return snapshot
