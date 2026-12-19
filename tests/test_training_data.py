import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cyclopeptide.chemistry.expansion import Atom, AtomGraph, Bond
from cyclopeptide.chemistry.coordinates import AtomCoordinate, bind_atom_coordinates
from cyclopeptide.flow.core import target_velocity
from cyclopeptide.flow.trainable import LinearConditionalVelocity
from cyclopeptide.flow.training_data import LabeledStructure, build_training_pairs


def example(source="s1", parent="p1"):
    graph = AtomGraph((Atom(0, "u", "a", "C", 0, "", "", "T"),
                       Atom(1, "u", "b", "N", 0, "", "", "T"),
                       Atom(2, "u", "c", "O", 0, "", "", "T")),
                      (Bond(0, 1, 1.0, "unit", "unit"),))
    return LabeledStructure(source, parent, graph,
                            [[10, 1, 0], [12, 3, 0]], [0, 1],
                            [[0, 0, 0], [1, 2, 3], [4, 5, 6]], [0, 2])


class TrainingDataTests(unittest.TestCase):
    def test_reproducibility_isolation_and_training_interoperation(self):
        examples = [example("s1", "p1"), example("s2", "p2"), example("s3", "p1")]
        split = {"train": ["p1"], "val": ["p2"], "test": []}
        state = random.getstate()
        pairs = build_training_pairs(examples, split, seed=47, replicas=2)
        self.assertEqual(state, random.getstate())
        self.assertEqual(pairs, build_training_pairs(reversed(examples), split, seed=47, replicas=2))
        self.assertNotEqual(pairs, build_training_pairs(examples, split, seed=48, replicas=2))
        self.assertEqual(len(pairs), 12)
        self.assertTrue(all(r.split == ("train" if r.parent_id == "p1" else "val") for r in pairs))
        subset = build_training_pairs([examples[1]], {"train": [], "val": ["p2"], "test": []},
                                      seed=47, replicas=2)
        self.assertEqual(tuple(r for r in pairs if r.source_id == "s2"), subset)
        loss, gradient = LinearConditionalVelocity().loss_and_gradient([r.sample for r in pairs])
        self.assertGreaterEqual(loss, 0)
        self.assertEqual(len(gradient), 4)

    def test_conditions_mask_and_perturbed_retained_coordinates(self):
        pairs = build_training_pairs([example()], {"train": ["p1"], "val": [], "test": []}, seed=5)
        glob, repair = pairs
        self.assertEqual((glob.mode, repair.mode), ("glob", "repair"))
        self.assertEqual(set(glob.sample.condition.data), {"mode", "target_coordinates", "interface_indices"})
        data = repair.sample.condition.data
        self.assertEqual(data["retained_indices"], (0, 2))
        self.assertEqual(data["retained_coordinates"], (repair.sample.start[0], repair.sample.start[2]))
        self.assertIsNone(data["shape_hint"])
        self.assertIsNone(data["contact_hint"])
        self.assertNotIn("endpoint", data)
        self.assertNotIn("endpoint", glob.sample.condition.data)
        self.assertNotEqual(data["retained_coordinates"], (repair.sample.endpoint[0], repair.sample.endpoint[2]))
        for v in target_velocity(repair.sample.start, repair.sample.endpoint):
            self.assertNotEqual(v, (0.0, 0.0, 0.0))
        self.assertNotEqual(glob.sample.start, glob.sample.endpoint)
        self.assertTrue(0 <= repair.sample.time < 1)

    def test_inputs_and_pairs_do_not_alias(self):
        e = example()
        records = build_training_pairs([e], {"train": ["p1"], "val": [], "test": []},
                                       seed=3, replicas=2)
        first, second = records[:2]
        e.endpoint[0][0] = 999
        e.target_coordinates[0][0] = 999
        e.retained_indices[0] = 1
        self.assertEqual(first.sample.endpoint[0], (0, 0, 0))
        self.assertEqual(first.sample.condition.data["target_coordinates"][0], (10, 1, 0))
        first.sample.condition.data["mode"] = "modified"
        self.assertEqual(first.sample.condition.data["mode"], "glob")
        self.assertEqual(second.sample.condition.data["mode"], "repair")
        self.assertIsNot(first.sample.condition.graph, second.sample.condition.graph)
        self.assertEqual(records[3].sample.condition.data["retained_indices"], (0, 2))

    def test_invalid_splits_conditions_and_scales(self):
        e = example()
        valid = {"train": ["p1"], "val": [], "test": []}
        bad_splits = ({"train": ["p1"], "val": ["p1"], "test": []},
                      {"train": [], "val": [], "test": []},
                      {"train": ["p1", "p2"], "val": [], "test": []},
                      {"train": ["p1"], "val": []})
        for split in bad_splits:
            with self.subTest(split=split), self.assertRaises(ValueError):
                build_training_pairs([e], split, seed=1)
        for kwargs in ({"seed": True}, {"seed": 1, "replicas": 0},
                       {"seed": 1, "retained_sigma": 0},
                       {"seed": 1, "global_sigma": float("nan")},
                       {"seed": 1, "fragment_sigma": -1}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                build_training_pairs([e], valid, **kwargs)
        with self.assertRaises(ValueError):
            build_training_pairs([e, e], valid, seed=1)
        for field, bad in (("interface_indices", []), ("interface_indices", [2]),
                           ("interface_indices", [True]), ("retained_indices", []),
                           ("retained_indices", [0, 0]), ("retained_indices", [0, 1, 2]),
                           ("retained_indices", [4]), ("graph", {"endpoint": e.endpoint}),
                           ("target_coordinates", [[float("inf"), 0, 0]]),
                           ("target_coordinates", e.endpoint),
                           ("endpoint", [[0, 0, 0]])):
            values = dict(e.__dict__)
            values[field] = bad
            with self.subTest(field=field, bad=bad), self.assertRaises(ValueError):
                build_training_pairs([LabeledStructure(**values)], valid, seed=1)

    def test_unrepresentable_corruption_rejected(self):
        e = example()
        e.endpoint[0][:] = [1e308, 1e308, 1e308]
        with self.assertRaisesRegex(ValueError, "change every"):
            build_training_pairs([e], {"train": ["p1"], "val": [], "test": []}, seed=1)

    def test_duplicate_graph_bond_rejected_before_training(self):
        e = example()
        graph = AtomGraph(e.graph.atoms, e.graph.bonds + (Bond(1, 0, 1.0, "unit", "unit"),))
        fields = dict(e.__dict__)
        fields['graph'] = graph
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            build_training_pairs([LabeledStructure(**fields)], {"train": ["p1"], "val": [], "test": []}, seed=1)

    def test_numerically_unchanged_global_corruption_is_rejected(self):
        e = example()
        fields = dict(e.__dict__)
        fields.update(target_coordinates=[(1, 1, 1)], interface_indices=[0],
                      endpoint=[(1, 1, 1)] * 3)
        with self.assertRaisesRegex(ValueError, 'change every'):
            build_training_pairs([LabeledStructure(**fields)],
                                 {"train": ["p1"], "val": [], "test": []},
                                 seed=1, global_sigma=1e-300)

    def test_interface_cannot_embed_complete_clean_endpoint(self):
        e = example()
        fields = dict(e.__dict__)
        fields['target_coordinates'] = list(reversed(e.endpoint)) + [[99, 99, 99]]
        fields['interface_indices'] = [0, 1, 2]
        with self.assertRaisesRegex(ValueError, 'target contains every'):
            build_training_pairs([LabeledStructure(**fields)],
                                 {"train": ["p1"], "val": [], "test": []}, seed=1)

    def test_noninterface_target_cannot_embed_clean_endpoint(self):
        e = example()
        fields = dict(e.__dict__)
        fields['target_coordinates'] = [[99, 99, 99]] + e.endpoint
        fields['interface_indices'] = [0]
        with self.assertRaisesRegex(ValueError, 'target contains every'):
            build_training_pairs([LabeledStructure(**fields)],
                                 {"train": ["p1"], "val": [], "test": []}, seed=1)

    def test_bound_endpoint_aligns_atom_records_and_checks_graph(self):
        e = example()
        records = [AtomCoordinate(atom, tuple(row)) for atom, row in zip(e.graph.atoms, e.endpoint)]
        bound = bind_atom_coordinates(e.graph, reversed(records))
        fields = dict(e.__dict__)
        fields['endpoint'] = bound
        pairs = build_training_pairs([LabeledStructure(**fields)], {"train": ["p1"], "val": [], "test": []}, seed=1)
        self.assertEqual(pairs[0].sample.endpoint, tuple(tuple(x) for x in e.endpoint))
        fields['graph'] = AtomGraph(e.graph.atoms, ())
        with self.assertRaisesRegex(ValueError, 'does not match'):
            build_training_pairs([LabeledStructure(**fields)], {"train": ["p1"], "val": [], "test": []}, seed=1)


if __name__ == "__main__":
    unittest.main()
