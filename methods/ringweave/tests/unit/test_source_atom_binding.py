"""Pure synthetic identity-binding tests; no structural files are read."""
import math
from pathlib import Path
import sys
import unittest
from dataclasses import FrozenInstanceError, replace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from ringweave.chemistry.coordinates import bind_atom_coordinates
from ringweave.chemistry.expansion import Atom, AtomGraph, Bond
from ringweave.chemistry.source_atom_binding import (
    GraphRowSource, MAX_ATOMS, MAX_LABEL_LENGTH, SourceAtom, SourceAtomKey,
    bind_source_atoms,
)
from ringweave.flow.training_data import _graph


def key(chain, atom="CA", *, insertion=None, altloc=None):
    return SourceAtomKey("model1", "assembly1", chain, "17", insertion,
                         "SYN", atom, altloc)


class SourceAtomBindingTests(unittest.TestCase):
    def setUp(self):
        self.a, self.b, self.c = key("A"), key("B"), key("A", "N")
        self.atoms = [Atom(0, "u0", "CA", "C", 0, "", "", "T"),
                      Atom(1, "u1", "CA", "C", 0, "", "", "T"),
                      Atom(2, "u0", "N", "N", 0, "", "", "T")]
        self.bonds = [Bond(0, 2, 1, "explicit", "declared")]
        self.graph = AtomGraph(self.atoms, self.bonds)
        self.sources = [SourceAtom(self.c, "N", [3, 4, 5]),
                        SourceAtom(self.b, "C", [6, 7, 8]),
                        SourceAtom(self.a, "C", [0, 1, 2])]
        self.mapping = [GraphRowSource(1, self.b), GraphRowSource(2, self.c),
                        GraphRowSource(0, self.a)]

    def bind(self, **overrides):
        return bind_source_atoms(overrides.get("graph", self.graph),
                                 overrides.get("sources", self.sources),
                                 overrides.get("mapping", self.mapping))

    def test_permutations_key_by_chain_and_call_existing_binder(self):
        with patch("ringweave.chemistry.source_atom_binding.bind_atom_coordinates",
                   wraps=bind_atom_coordinates) as binder:
            result = self.bind()
        binder.assert_called_once()
        self.assertEqual(result.row_keys, (self.a, self.b, self.c))
        self.assertEqual(result.bound.coordinates, ((0., 1., 2.), (6., 7., 8.), (3., 4., 5.)))
        self.assertEqual(result, self.bind(sources=list(reversed(self.sources)),
                                           mapping=list(reversed(self.mapping))))
        self.assertEqual(result.bound.graph, AtomGraph(tuple(self.atoms), tuple(self.bonds)))

    def test_explicit_mapping_is_required_and_does_not_guess_by_name(self):
        with self.assertRaises(ValueError):
            self.bind(mapping=[])
        swapped = [GraphRowSource(0, self.b), GraphRowSource(1, self.a),
                   GraphRowSource(2, self.c)]
        self.assertEqual(self.bind(mapping=swapped).bound.coordinates[0], (6., 7., 8.))

    def test_duplicate_and_missing_source_or_mapping(self):
        cases = [
            {"sources": self.sources + [self.sources[0]]},
            {"sources": self.sources[:-1]},
            {"sources": self.sources + [SourceAtom(key("Z"), "C", [1, 2, 3])]},
            {"mapping": self.mapping[:-1]},
            {"mapping": self.mapping + [self.mapping[0]]},
            {"mapping": [GraphRowSource(0, self.a), GraphRowSource(0, self.b),
                         GraphRowSource(2, self.c)]},
            {"mapping": [GraphRowSource(0, self.a), GraphRowSource(1, self.a),
                         GraphRowSource(2, self.c)]},
            {"mapping": [GraphRowSource(0, key("unknown")), GraphRowSource(1, self.b),
                         GraphRowSource(2, self.c)]},
            {"mapping": [GraphRowSource(99, self.a), GraphRowSource(1, self.b),
                         GraphRowSource(2, self.c)]},
        ]
        for case in cases:
            with self.subTest(case=case), self.assertRaises(ValueError):
                self.bind(**case)

    def test_element_mismatch_is_rejected(self):
        sources = self.sources.copy()
        sources[0] = SourceAtom(self.c, "O", [3, 4, 5])
        with self.assertRaisesRegex(ValueError, "elements"):
            self.bind(sources=sources)
        # Identifiers alone do not authorize a mismatched graph atom.
        with self.assertRaisesRegex(ValueError, "elements"):
            self.bind(mapping=[GraphRowSource(0, self.c), GraphRowSource(1, self.b),
                               GraphRowSource(2, self.a)])

    def test_invalid_coordinates_are_rejected(self):
        for value in ([], [1, 2], [1, 2, 3, 4], [1, 2, math.nan],
                      [1, 2, math.inf], [1, 2, True], [1, 2, "3"],
                      [1, 2, 10 ** 500]):
            with self.subTest(value=value), self.assertRaises(ValueError):
                SourceAtom(self.a, "C", value)

    def test_source_coordinates_convert_to_float_before_binding(self):
        original = 2**53 + 1
        source = SourceAtom(self.a, "C", [original, 1.25, 2])
        self.assertIs(type(source.coordinate[0]), float)
        self.assertEqual(source.coordinate[0], float(original))
        self.assertNotEqual(int(source.coordinate[0]), original)
        self.assertEqual(source.coordinate[1:], (1.25, 2.0))
        sources = self.sources.copy()
        sources[2] = source
        bound = self.bind(sources=sources)
        self.assertEqual(bound.bound.coordinates[0], source.coordinate)
        self.assertNotEqual(int(bound.bound.coordinates[0][0]), original)

    def test_snapshot_does_not_change_after_caller_mutation(self):
        coord = [9, 10, 11]
        source = SourceAtom(self.a, "C", coord)
        coord[0] = 123
        self.assertEqual(source.coordinate, (9., 10., 11.))
        self.sources[2] = source
        result = self.bind()
        self.atoms[0] = replace(self.atoms[0], element="O")
        self.bonds.clear()
        self.sources.clear()
        self.mapping.clear()
        self.assertEqual(result.bound.coordinates[0], (9., 10., 11.))
        self.assertEqual(result.bound.graph.atoms[0].element, "C")
        self.assertEqual(len(result.bound.graph.bonds), 1)
        with self.assertRaises(FrozenInstanceError):
            result.row_keys[0].chain = "changed"

    def test_literal_absence_and_cif_like_tokens_remain_distinct(self):
        none_key = key("A", insertion=None, altloc=None)
        dot_key = key("A", insertion=".", altloc="?")
        self.assertNotEqual(none_key, dot_key)
        with self.assertRaises(ValueError):
            key("A", insertion=" ")
        with self.assertRaises(ValueError):
            key("A", altloc="")
        with self.assertRaises(ValueError):
            key("A", atom="")
        with self.assertRaises(TypeError):
            SourceAtomKey("model", "assembly", "chain", "res", None, "C", "N")

    def test_explicit_limits_and_restricted_inputs(self):
        with self.assertRaises(ValueError):
            key("X" * (MAX_LABEL_LENGTH + 1))
        with self.assertRaises(ValueError):
            self.bind(sources=self.sources * (MAX_ATOMS + 1))
        with self.assertRaises(ValueError):
            self.bind(sources=iter(self.sources))
        with self.assertRaises(ValueError):
            self.bind(mapping=iter(self.mapping))
        with self.assertRaises(ValueError):
            SourceAtom(self.a, "C", iter([0, 1, 2]))
        with self.assertRaises(ValueError):
            GraphRowSource(True, self.a)

    def test_invalid_bond_graphs_match_training_contract(self):
        invalid_bonds = (
            [Bond(0, 99, 1, "src", "kind")],
            [Bond(-1, 1, 1, "src", "kind")],
            [Bond(0, 0, 1, "src", "kind")],
            [Bond(0, 1, 1, "src", "kind"), Bond(0, 1, 2, "src", "kind")],
            [Bond(0, 1, 1, "src", "kind"), Bond(1, 0, 2, "src", "kind")],
            [Bond(0, 1, 7, "src", "kind")],
            [Bond(0, 1, 10 ** 500, "src", "kind")],
            [Bond(0, 1, float("nan"), "src", "kind")],
            [Bond(0, 1, float("inf"), "src", "kind")],
            [Bond(0, 1, True, "src", "kind")],
        )
        for bonds in invalid_bonds:
            with self.subTest(bonds=bonds):
                frozen_graph = AtomGraph(tuple(self.atoms), tuple(bonds))
                with self.assertRaises(ValueError):
                    _graph(frozen_graph, len(self.atoms))
                with self.assertRaises(ValueError):
                    self.bind(graph=AtomGraph(self.atoms, bonds))

    def test_valid_bond_order_preserves_value_type_and_matches_training(self):
        for order in (1, 1.0, 1.5, 2, 2.0, 3, 3.0):
            with self.subTest(order=order, type=type(order)):
                bond = Bond(0, 1, order, "src", "kind")
                graph = AtomGraph(self.atoms, [bond])
                result = self.bind(graph=graph)
                validated = _graph(AtomGraph(tuple(self.atoms), (bond,)), len(self.atoms))
                self.assertEqual(result.bound.graph, validated)
                self.assertIs(type(result.bound.graph.bonds[0].order), type(order))
                self.assertEqual(result.bound.graph.bonds[0].order, order)
                self.assertEqual(result.bound.coordinates, ((0., 1., 2.), (6., 7., 8.), (3., 4., 5.)))
                # The graph returned by _graph is also accepted downstream.
                self.assertEqual(_graph(result.bound.graph, 3), result.bound.graph)

    def test_invalid_graph_fails_and_does_not_accept_mutable_fields(self):
        for graph in (AtomGraph([], []),
                      AtomGraph([replace(self.atoms[0], index=1)], []),
                      AtomGraph([replace(self.atoms[0], name=[])], []),
                      AtomGraph(self.atoms, [replace(self.bonds[0], source=[])])):
            with self.subTest(graph=graph), self.assertRaises(ValueError):
                self.bind(graph=graph)


if __name__ == "__main__":
    unittest.main()
