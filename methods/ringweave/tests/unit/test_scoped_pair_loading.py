import copy
import unittest
from dataclasses import replace

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))

from ringweave.chemistry.expansion import Atom, AtomGraph, Bond
from ringweave.flow.split_scoped_loading import ManifestEntry
from ringweave.flow.scoped_pair_loading import load_scoped_pairs
from ringweave.flow.training_data import LabeledStructure, build_training_pairs


def example(source, parent, offset=0):
    graph = AtomGraph((Atom(0, "u", "a", "C", 0, "", "", "T"),
                       Atom(1, "u", "b", "N", 0, "", "", "T"),
                       Atom(2, "u", "c", "O", 0, "", "", "T")),
                      (Bond(0, 1, 1.0, "unit", "unit"),))
    return LabeledStructure(source, parent, graph, [[10, 1, 0], [12, 3, 0]],
                            [0, 1], [[offset, 0, 0], [1, 2, 3], [4, 5, 6]], [0, 2])


class ScopedPairLoadingTests(unittest.TestCase):
    def setUp(self):
        self.manifest = (ManifestEntry("t2", "p1", "train"),
                         ManifestEntry("holdout", "p3", "test"),
                         ManifestEntry("v1", "p2", "val"),
                         ManifestEntry("t1", "p1", "train"))
        self.examples = {"t1": example("t1", "p1", 0.1),
                         "t2": example("t2", "p1", 0.2),
                         "v1": example("v1", "p2", 0.3)}
        self.calls = []

    def fetch(self, source):
        self.calls.append(source)
        if source == "holdout":
            raise AssertionError("test truth was requested")
        return self.examples[source]

    def load(self, manifest=None, fetcher=None, **kwargs):
        return load_scoped_pairs(self.manifest if manifest is None else manifest,
                                 fetcher=self.fetch if fetcher is None else fetcher,
                                 seed=17, **kwargs)

    def test_selected_subsets_equal_single_builder_and_order(self):
        result = self.load(replicas=2, global_sigma=1.3, retained_sigma=.2,
                           fragment_sigma=.8)
        expected = build_training_pairs(
            list(self.examples.values()), {"train": ["p1"], "val": ["p2"], "test": []},
            seed=17, replicas=2, global_sigma=1.3, retained_sigma=.2, fragment_sigma=.8)
        self.assertEqual(result, expected)
        self.assertEqual(self.calls, ["t2", "v1", "t1"])
        self.assertEqual({record.split for record in result}, {"train", "val"})
        self.calls.clear()
        self.assertEqual(self.load(manifest=tuple(reversed(self.manifest)), replicas=2,
                                   global_sigma=1.3, retained_sigma=.2, fragment_sigma=.8), expected)

    def test_complete_manifest_rejected_before_first_fetch(self):
        bad_manifests = (
            (),
            tuple(e for e in self.manifest if e.split != "train"),
            tuple(e for e in self.manifest if e.split != "val"),
            self.manifest + (ManifestEntry("t1", "other", "test"),),
            self.manifest + (ManifestEntry("other", "p1", "test"),),
            self.manifest + (ManifestEntry("other", "p1", "val"),),
            self.manifest + (ManifestEntry("bad", "p4", "unknown"),),
            self.manifest + (ManifestEntry(" ", "p4", "test"),),
            list(self.manifest),
        )
        for manifest in bad_manifests:
            with self.subTest(manifest=manifest), self.assertRaises(ValueError):
                self.load(manifest=manifest)
            self.assertEqual(self.calls, [])

    def test_invalid_options_rejected_before_first_fetch(self):
        for kwargs in ({"replicas": 0}, {"replicas": True}, {"global_sigma": 0},
                       {"retained_sigma": float("nan")}, {"fragment_sigma": -1}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                self.load(**kwargs)
            self.assertEqual(self.calls, [])
        for seed in (True, "17"):
            with self.subTest(seed=seed), self.assertRaises(ValueError):
                load_scoped_pairs(self.manifest, fetcher=self.fetch, seed=seed)
            self.assertEqual(self.calls, [])

    def test_wrong_source_parent_and_type_fail_without_partial_return(self):
        for requested in ("t2", "v1"):
            for field in ("source_id", "parent_id", "type"):
                self.calls.clear()
                def fetch(source):
                    value = self.fetch(source)
                    if source != requested:
                        return value
                    return object() if field == "type" else replace(value, **{field: "fake"})
                result = None
                with self.subTest(requested=requested, field=field), self.assertRaises(ValueError):
                    result = self.load(fetcher=fetch)
                self.assertIsNone(result)
                self.assertEqual(self.calls[-1], requested)
                self.assertNotIn("holdout", self.calls)

    def test_snapshot_before_next_fetch_is_independent(self):
        originals = copy.deepcopy(self.examples)
        def fetch(source):
            value = self.fetch(source)
            if source == "v1":
                self.examples["t2"].endpoint[0][0] = 999
                self.examples["t2"].target_coordinates[0][0] = 999
                self.examples["t2"].retained_indices[0] = 1
            return value
        result = self.load(fetcher=fetch)
        expected = build_training_pairs(list(originals.values()),
                    {"train": ["p1"], "val": ["p2"], "test": []}, seed=17)
        self.assertEqual(result, expected)
        self.assertEqual(self.calls, ["t2", "v1", "t1"])

    def test_later_callback_exception_propagates_without_result(self):
        class FetchError(Exception):
            pass
        def fetch(source):
            self.calls.append(source)
            if source == "v1":
                raise FetchError("failed fetch")
            return self.examples[source]
        result = None
        with self.assertRaisesRegex(FetchError, "failed fetch"):
            result = self.load(fetcher=fetch)
        self.assertIsNone(result)
        self.assertEqual(self.calls, ["t2", "v1"])


if __name__ == "__main__":
    unittest.main()
