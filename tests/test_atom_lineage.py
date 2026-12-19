import sys
import unittest
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from cyclopeptide.chemistry.atom_lineage import crossover_with_atom_mapping, inherited_base_atom_indices
from cyclopeptide.chemistry.expansion import AtomGraph, AtomTemplate, TemplateBond, UnitTemplate, expand_units
from cyclopeptide.chemistry.subgraph import Edge, Endpoint, Seam, Unit, UnitGraph, inherit_subgraph
from cyclopeptide.flow import repair_initial


def graph(prefix):
    units = tuple(Unit(prefix + str(i), 'res', 'L', ('left', 'right')) for i in range(3))
    edges = tuple(Edge(Endpoint(prefix + str(i), 'right'),
                       Endpoint(prefix + str(i + 1), 'left'), 'link') for i in range(2))
    return UnitGraph(units, edges)


def build():
    template = UnitTemplate('res', (AtomTemplate('a', 'C'), AtomTemplate('b', 'N')),
                            (TemplateBond('a', 'b', 1),), (('left', 'a'), ('right', 'b')), 'L')
    base, donor = graph('a'), graph('b')
    result = inherit_subgraph(base, donor, frozenset({'a1'}), frozenset({'b1'}),
        (Seam(Endpoint('a0', 'right'), Endpoint('b1', 'left'), 'link'),
         Seam(Endpoint('a2', 'left'), Endpoint('b1', 'right'), 'link')))
    templates = {('res', 'L'): template}
    return (expand_units(base, templates, {'link': 1}),
            expand_units(result.graph, templates, {'link': 1}), result.lineage)


class AtomLineageTests(unittest.TestCase):
    def test_single_operation_binds_lineage_to_created_child(self):
        atom = UnitTemplate('R', (AtomTemplate('a', 'C'),), (), (), '')
        base = UnitGraph((Unit('a', 'R', '', ()), Unit('b', 'R', '', ())), ())
        donor = UnitGraph((), ())
        kwargs = dict(templates={('R', ''): atom}, connection_orders={},
                      compatibility=lambda *args: True, validate_graph=lambda graph: True)
        first = crossover_with_atom_mapping(base, donor, frozenset({'a'}), frozenset(), (), **kwargs)
        second = crossover_with_atom_mapping(base, donor, frozenset({'b'}), frozenset(), (), **kwargs)
        self.assertEqual(first.unit_graph, second.unit_graph)
        self.assertEqual(first.inherited_pairs, ((0, 1),))
        self.assertEqual(second.inherited_pairs, ((0, 0),))
        kwargs['validate_graph'] = lambda graph: False
        with self.assertRaisesRegex(ValueError, 'whole-graph'):
            crossover_with_atom_mapping(base, donor, frozenset({'a'}), frozenset(), (), **kwargs)

    def test_parent_index_mapping_reordered_units_and_repair(self):
        parent, child, lineage = build()
        mapping = inherited_base_atom_indices(parent, child, lineage)
        self.assertEqual(mapping, {0: 0, 1: 1, 2: 4, 3: 5})
        parent_coords = tuple((i, 0, 0) for i in range(6))
        start = repair_initial(parent_coords, 6, mapping, {4: (9, 0, 0), 5: (10, 0, 0)},
                               {4: (0, 0, 0), 5: (0, 0, 0)})
        self.assertEqual(start, ((0, 0, 0), (1, 0, 0), (4, 0, 0), (5, 0, 0), (9, 0, 0), (10, 0, 0)))

    def test_mismatched_atom_identity_is_rejected(self):
        parent, child, lineage = build()
        altered = replace(child.atoms[0], unit_template='other')
        with self.assertRaisesRegex(ValueError, 'identity'):
            inherited_base_atom_indices(parent, AtomGraph((altered,) + child.atoms[1:], child.bonds), lineage)

    def test_internal_retained_bond_difference_is_rejected(self):
        parent, child, lineage = build()
        modified_bond = replace(child.bonds[0], order=2.0)
        altered = AtomGraph(child.atoms, (modified_bond,) + child.bonds[1:])
        with self.assertRaisesRegex(ValueError, 'bonds differ'):
            inherited_base_atom_indices(parent, altered, lineage)

    def test_indices_and_lineage_are_checked(self):
        parent, child, lineage = build()
        altered = AtomGraph((replace(child.atoms[0], index=10),) + child.atoms[1:], child.bonds)
        with self.assertRaisesRegex(ValueError, 'indices'):
            inherited_base_atom_indices(parent, altered, lineage)
        altered_float = AtomGraph((replace(child.atoms[0], index=0.0),) + child.atoms[1:], child.bonds)
        with self.assertRaisesRegex(ValueError, 'indices'):
            inherited_base_atom_indices(parent, altered_float, lineage)
        with self.assertRaisesRegex(ValueError, 'duplicate child'):
            inherited_base_atom_indices(parent, child, replace(lineage, units=lineage.units + lineage.units[:1]))
        with self.assertRaisesRegex(ValueError, 'duplicate atom bond'):
            inherited_base_atom_indices(parent, AtomGraph(child.atoms, child.bonds + child.bonds[:1]), lineage)


if __name__ == '__main__':
    unittest.main()
