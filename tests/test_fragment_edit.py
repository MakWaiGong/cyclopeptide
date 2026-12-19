import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from cyclopeptide.chemistry.fragment_edit import FragmentSeam, edit_fragment
from cyclopeptide.chemistry.subgraph import Edge, Endpoint, Unit, UnitGraph


def endpoint(unit, port):
    return Endpoint(unit, port)


def edge(a, ap, b, bp, rule="bond"):
    return Edge(endpoint(a, ap), endpoint(b, bp), rule)


def unit(name):
    return Unit(name, "template", "L", ("l", "r", "x"))


def parent_graph():
    return UnitGraph(tuple(unit(x) for x in "ABCD"), (
        edge("A", "r", "B", "l"), edge("B", "r", "C", "l"),
        edge("C", "r", "D", "l"), edge("D", "r", "A", "l")))


def fragment_graph():
    # Fragment IDs can overlap the parent; lineage must disambiguate them.
    return UnitGraph((unit("B"), unit("Y")), (edge("B", "r", "Y", "l"),))


def seam(parent, port, fragment, frag_port, rule="new"):
    return FragmentSeam(endpoint(parent, port), endpoint(fragment, frag_port), rule)


def run(parent, fragment, remove=frozenset(), **kwargs):
    kwargs.setdefault("compatibility", lambda *args: True)
    kwargs.setdefault("validate_graph", lambda graph: True)
    return edit_fragment(parent, fragment, remove, **kwargs)


class FragmentEditTests(unittest.TestCase):
    def test_insert_on_explicitly_cut_edge_and_record_lineage(self):
        parent, fragment = parent_graph(), fragment_graph()
        result = run(parent, fragment, seams=(seam("A", "r", "B", "l"),
                                                seam("B", "l", "Y", "r")),
                     cut_edges=(edge("B", "l", "A", "r"),))
        self.assertEqual(len(result.graph.units), 6)
        self.assertEqual(len(result.graph.edges), 6)
        self.assertIs(result.lineage.parent_graph, parent)
        self.assertIs(result.lineage.fragment_graph, fragment)
        self.assertEqual(result.lineage.removed_edges, (parent.edges[0],))
        self.assertEqual([o.source for o in result.lineage.edges],
                         ["parent"] * 3 + ["fragment", "seam", "seam"])
        self.assertTrue(all(o.parent_cuts == (parent.edges[0],) for o in result.lineage.edges[-2:]))
        self.assertEqual([(o.child, o.source_unit) for o in result.lineage.units[-2:]],
                         [("fragment:0", "B"), ("fragment:1", "Y")])
        self.assertEqual(parent, parent_graph())
        self.assertEqual(fragment, fragment_graph())


    def test_replace_and_delete_are_explicit_and_preserve_removed_provenance(self):
        parent, fragment = parent_graph(), fragment_graph()
        result = run(parent, fragment, frozenset({"B"}),
                     seams=(seam("A", "r", "B", "l"), seam("C", "l", "Y", "r")))
        self.assertEqual(result.graph.residue_count, 5)
        self.assertEqual(result.lineage.removed_units, (parent.units[1],))
        self.assertEqual(result.lineage.removed_edges, parent.edges[:2])
        self.assertEqual(result.lineage.edges[-2].parent_cuts, (parent.edges[0],))
        self.assertEqual(result.lineage.edges[-1].parent_cuts, (parent.edges[1],))
        deleted = run(parent, UnitGraph((), ()), frozenset({"B"}), seams=(),
                      direct_edges=(edge("A", "r", "C", "l", "rejoin"),))
        self.assertEqual(deleted.graph.residue_count, 3)
        self.assertEqual(deleted.lineage.removed_edges, parent.edges[:2])
        self.assertEqual(deleted.lineage.edges[-1].source, "direct")
        self.assertEqual(deleted.lineage.edges[-1].parent_cuts, parent.edges[:2])
        self.assertEqual(parent, parent_graph())


    def test_missing_boundary_and_reused_or_occupied_fragment_ports_rejected(self):
        parent, fragment = parent_graph(), fragment_graph()
        with self.assertRaisesRegex(ValueError, "paired exactly once"):
            run(parent, fragment, frozenset({"B"}), seams=(seam("A", "r", "B", "l"),))
        with self.assertRaisesRegex(ValueError, "paired exactly once"):
            run(parent, fragment, frozenset({"B"}), seams=(seam("A", "r", "B", "l"),
                                                           seam("A", "r", "Y", "r")))
        with self.assertRaisesRegex(ValueError, "endpoint reused"):
            run(parent, fragment, frozenset({"B"}), seams=(seam("A", "r", "B", "l"),
                                                           seam("C", "l", "B", "l")))
        with self.assertRaisesRegex(ValueError, "already occupied"):
            run(parent, fragment, frozenset({"B"}), seams=(seam("A", "r", "B", "r"),
                                                           seam("C", "l", "Y", "r")))
        self.assertEqual(parent, parent_graph())
        self.assertEqual(fragment, fragment_graph())


    def test_unknown_cuts_ports_and_disconnected_selections_rejected(self):
        parent, fragment = parent_graph(), fragment_graph()
        with self.assertRaisesRegex(ValueError, "uniquely identify"):
            run(parent, fragment, seams=(), cut_edges=(edge("A", "r", "C", "l"),))
        with self.assertRaisesRegex(ValueError, "uniquely identify"):
            run(parent, fragment, seams=(), cut_edges=(parent.edges[0], parent.edges[0]))
        with self.assertRaisesRegex(ValueError, "retained parent"):
            run(parent, fragment, frozenset({"B"}), seams=(), cut_edges=(parent.edges[0],))
        with self.assertRaisesRegex(ValueError, "unknown fragment endpoint"):
            run(parent, fragment, frozenset({"B"}), seams=(seam("A", "r", "B", "wrong"),
                                                           seam("C", "l", "Y", "r")))
        with self.assertRaisesRegex(ValueError, "connected"):
            run(parent, fragment, frozenset({"A", "C"}), seams=())
        with self.assertRaisesRegex(ValueError, "connected"):
            run(parent, UnitGraph((unit("X"), unit("Y")), ()), seams=())


    def test_self_edges_and_unpaired_direct_endpoints_rejected(self):
        parent = parent_graph()
        one = UnitGraph((unit("X"),), ())
        with self.assertRaisesRegex(ValueError, "paired exactly once"):
            run(parent, one, frozenset({"B"}), seams=(),
                direct_edges=(edge("A", "r", "C", "x"),))
        # The two freed ports on A become a self-unit edge if B,C,D are removed.
        with self.assertRaisesRegex(ValueError, "self-unit"):
            run(parent, UnitGraph((), ()), frozenset({"B", "C", "D"}), seams=(),
                direct_edges=(edge("A", "r", "A", "l"),))
        loop = UnitGraph((unit("X"),), (edge("X", "l", "X", "r"),))
        with self.assertRaisesRegex(ValueError, "self-unit"):
            run(UnitGraph((), ()), loop, seams=())


    def test_validators_require_literal_true(self):
        for result in (False, None, 1):
            with self.subTest(result=result):
                parent = parent_graph()
                empty = UnitGraph((), ())
                kwargs = dict(seams=(), direct_edges=(edge("A", "r", "C", "l"),))
                with self.assertRaisesRegex(ValueError, "edge rejected"):
                    run(parent, empty, frozenset({"B"}), compatibility=lambda *a: result, **kwargs)
                with self.assertRaisesRegex(ValueError, "whole-graph"):
                    run(parent, empty, frozenset({"B"}), validate_graph=lambda g: result, **kwargs)
                self.assertEqual(parent, parent_graph())


    def test_callbacks_cover_every_child_edge_and_called_after_assembly(self):
        parent = parent_graph()
        seen = []
        def check(a, ap, b, bp, rule):
            seen.append((a.id, ap, b.id, bp, rule))
            return True
        def check_graph(graph):
            self.assertEqual(len(seen), len(graph.edges))
            return True
        result = run(parent, fragment_graph(), frozenset({"B"}),
                     seams=(seam("A", "r", "B", "l"), seam("C", "l", "Y", "r")),
                     compatibility=check, validate_graph=check_graph)
        self.assertEqual(len(seen), len(result.graph.edges))
        self.assertEqual({item[-1] for item in seen}, {"bond", "new"})


    def test_empty_noop_and_missing_validators_rejected(self):
        parent, empty = parent_graph(), UnitGraph((), ())
        with self.assertRaisesRegex(ValueError, "not a mutation"):
            run(parent, empty, seams=())
        with self.assertRaisesRegex(ValueError, "validators are required"):
            edit_fragment(parent, empty, frozenset({"B"}), seams=(),
                          compatibility=None, validate_graph=lambda _: True)


if __name__ == "__main__":
    unittest.main()
