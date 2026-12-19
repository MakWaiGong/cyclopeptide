import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from cyclopeptide.chemistry.expansion import AtomTemplate, TemplateBond, UnitTemplate, expand_units
from cyclopeptide.chemistry.subgraph import Edge, Endpoint, Unit, UnitGraph


class AtomExpansionTests(unittest.TestCase):
    def setUp(self):
        self.template = UnitTemplate('res', (AtomTemplate('N', 'N', 1), AtomTemplate('C', 'C')),
                                     (TemplateBond('N', 'C', 1),), (('left', 'N'), ('right', 'C')), 'L')
        self.graph = UnitGraph((Unit('u0', 'res', 'L', ('left', 'right')),
                                Unit('u1', 'res', 'L', ('left', 'right'))),
                               (Edge(Endpoint('u0', 'right'), Endpoint('u1', 'left'), 'link'),))

    def test_expansion_and_rho(self):
        result = expand_units(self.graph, {('res', 'L'): self.template}, {'link': 1})
        self.assertEqual(result.atom_to_unit, ('u0', 'u0', 'u1', 'u1'))
        self.assertEqual([(b.first, b.second, b.order, b.source) for b in result.bonds],
                         [(0, 1, 1, 'template'), (2, 3, 1, 'template'), (1, 2, 1, 'link')])
        self.assertEqual(result.atoms[0].formal_charge, 1)
        self.assertEqual(result.atoms[0].unit_stereochemistry, 'L')
        self.assertEqual([b.origin_kind for b in result.bonds], ['template', 'template', 'connection'])

    def test_missing_templates_rules_ports_and_bad_order(self):
        for templates, rules in (({}, {'link': 1}), ({('res', 'L'): self.template}, {}),
                                 ({('res', 'L'): self.template}, {'link': 1.25})):
            with self.subTest(templates=templates, rules=rules), self.assertRaises(ValueError):
                expand_units(self.graph, templates, rules)
        bad = UnitGraph((Unit('x', 'res', 'L', ('left',)),), ())
        with self.assertRaisesRegex(ValueError, 'ports do not match'):
            expand_units(bad, {('res', 'L'): self.template}, {})

    def test_template_rejects_ambiguous_structure(self):
        atom = AtomTemplate('A', 'C')
        with self.assertRaises(ValueError):
            UnitTemplate('x', (atom, atom), (), ())
        with self.assertRaises(ValueError):
            UnitTemplate('x', (atom,), (), (('x', 'missing'),))
        with self.assertRaises(ValueError):
            UnitTemplate('x', (atom,), (TemplateBond('A', 'missing', 1),), ())
        with self.assertRaises(ValueError):
            TemplateBond('A', 'A', 1)

    def test_unit_stereochemistry_must_match_template(self):
        graph = UnitGraph((Unit('x', 'res', 'D', ('left', 'right')),), ())
        with self.assertRaisesRegex(ValueError, 'template'):
            expand_units(graph, {('res', 'L'): self.template}, {})
        with self.assertRaisesRegex(ValueError, 'stereochemistry'):
            expand_units(graph, {('res', 'D'): self.template}, {})

    def test_expansion_preserves_unit_stereo_and_connection_origin(self):
        atom = (AtomTemplate('A', 'C'),)
        l = UnitTemplate('res', atom, (), (('p', 'A'),), 'L')
        d = UnitTemplate('res', atom, (), (('p', 'A'),), 'D')
        def result(stereo, template):
            graph = UnitGraph((Unit('u', 'res', stereo, ('p',)),), ())
            return expand_units(graph, {('res', stereo): template}, {})
        self.assertNotEqual(result('L', l), result('D', d))
        both = UnitGraph((Unit('a', 'res', 'L', ('p',)), Unit('b', 'res', 'D', ('p',))), ())
        combined = expand_units(both, {('res', 'L'): l, ('res', 'D'): d}, {})
        self.assertEqual([atom.unit_stereochemistry for atom in combined.atoms], ['L', 'D'])
        graph = UnitGraph((Unit('a', 'res', 'L', ('p',)), Unit('b', 'res', 'L', ('p',))),
                          (Edge(Endpoint('a', 'p'), Endpoint('b', 'p'), 'template'),))
        bond = expand_units(graph, {('res', 'L'): l}, {'template': 1}).bonds[0]
        self.assertEqual((bond.source, bond.origin_kind), ('template', 'connection'))
        with self.assertRaises(ValueError):
            TemplateBond('A', 'B', 1+0j)

    def test_connection_cannot_duplicate_an_existing_internal_bond(self):
        graph = UnitGraph((Unit('u', 'res', 'L', ('left', 'right')),),
                          (Edge(Endpoint('u', 'left'), Endpoint('u', 'right'), 'link'),))
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            expand_units(graph, {('res', 'L'): self.template}, {'link': 1})


if __name__ == '__main__':
    unittest.main()
