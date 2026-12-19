import random
import sys
import unittest
from dataclasses import replace
from unittest.mock import patch
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cyclopeptide.chemistry.expansion import Atom, AtomGraph, Bond
from cyclopeptide.flow.repair_velocity import RepairConditionalVelocity
from cyclopeptide.flow.training import train_repair_velocity
from cyclopeptide.flow.training_data import LabeledStructure, PairRecord, build_training_pairs


def example(source, parent, offset=0):
    graph = AtomGraph((Atom(0, "u", "a", "C", 0, "", "", "T"),
                       Atom(1, "u", "b", "N", 0, "", "", "T"),
                       Atom(2, "u", "c", "O", 0, "", "", "T")),
                      (Bond(0, 1, 1.0, "unit", "unit"),))
    return LabeledStructure(source, parent, graph, [[6, 1, 0], [8, 3, 0]], [0, 1],
                            [[offset, 0, 0], [1 + offset, 2, 3], [4 + offset, 5, 6]], [0, 2])


def records():
    return build_training_pairs([example("s1", "p1"), example("s2", "p2", .1),
                                 example("s3", "p3", .2)],
                                {"train": ["p1"], "val": ["p2"], "test": ["p3"]},
                                seed=7, replicas=2)


class ForbiddenTestRecord(PairRecord):
    @property
    def sample(self):
        raise AssertionError("test sample was accessed")


class FlowTrainingTests(unittest.TestCase):
    def test_replay_loss_decreases_and_test_never_read(self):
        data = tuple(ForbiddenTestRecord(**r.__dict__) if r.split == "test" else r
                     for r in records())
        rng = random.getstate()
        kwargs = dict(alpha=.4, epochs=25, learning_rate=.005, seed=12)
        first = train_repair_velocity(data, **kwargs)
        second = train_repair_velocity(reversed(data), **kwargs)
        self.assertEqual(first, second)
        self.assertEqual(random.getstate(), rng)
        self.assertLess(first.train_loss[-1], first.train_loss[0])
        self.assertLess(first.val_loss[-1], first.val_loss[0])
        self.assertEqual(first.val_loss[first.best_epoch], min(first.val_loss))

    def test_best_snapshot_is_exact_actual_validation_epoch(self):
        data = records()
        options = dict(alpha=.35, learning_rate=.06, parameters=[0.0] * 14)
        result = train_repair_velocity(data, epochs=12, **options)
        self.assertGreater(result.best_epoch, 0)
        self.assertLess(result.best_epoch, 12)
        self.assertGreater(result.val_loss[-1], result.val_loss[result.best_epoch])
        replay = train_repair_velocity(data, epochs=max(1, result.best_epoch), **options)
        self.assertEqual(result.best_parameters, replay.best_parameters)
        manual = RepairConditionalVelocity()
        for _ in range(result.best_epoch):
            gradients = [manual.loss_and_gradient([r.sample for r in data
                         if r.split == "train" and r.mode == mode])[1]
                         for mode in ("glob", "repair")]
            manual.parameters = tuple(w - .06 * (.65 * gradients[0][i] + .35 * gradients[1][i])
                                      for i, w in enumerate(manual.parameters))
        for actual, expected in zip(result.best_parameters, manual.parameters):
            self.assertAlmostEqual(actual, expected, places=14)
        model = RepairConditionalVelocity(result.best_parameters)
        split_loss = []
        for mode in ("glob", "repair"):
            samples = [r.sample for r in data if r.split == "val" and r.mode == mode]
            split_loss.append(model.loss_and_gradient(samples)[0])
        self.assertAlmostEqual(result.val_loss[result.best_epoch],
                               .65 * split_loss[0] + .35 * split_loss[1])

    def test_unequal_branch_counts_weight_loss_and_gradient(self):
        data = records()
        data = tuple(r for r in data if not (r.split in ("train", "val") and
                                              r.mode == "repair" and r.replica == 1))
        alpha, rate = .8, .001
        model = RepairConditionalVelocity()
        objectives = {}
        for split in ("train", "val"):
            per = [model.loss_and_gradient([r.sample for r in data if r.split == split and r.mode == mode])
                   for mode in ("glob", "repair")]
            objectives[split] = (sum(w * p[0] for w, p in zip((1-alpha, alpha), per)),
                                 tuple(sum(w * p[1][i] for w, p in zip((1-alpha, alpha), per))
                                       for i in range(14)))
        result = train_repair_velocity(data, alpha=alpha, epochs=1, learning_rate=rate)
        self.assertAlmostEqual(result.train_loss[0], objectives["train"][0])
        self.assertAlmostEqual(result.val_loss[0], objectives["val"][0])
        model.parameters = tuple(-rate * g for g in objectives["train"][1])
        expected = sum(w * model.loss_and_gradient([r.sample for r in data
                       if r.split == "train" and r.mode == mode])[0]
                       for w, mode in zip((1-alpha, alpha), ("glob", "repair")))
        self.assertAlmostEqual(result.train_loss[1], expected)

    def test_missing_data_rejected_before_model_construction(self):
        data = records()
        with patch("cyclopeptide.flow.training.RepairConditionalVelocity") as model:
            for values in ([], [r for r in data if r.split != "val"],
                           [r for r in data if not (r.split == "val" and r.mode == "repair")],
                           [r for r in data if r.split != "train"]):
                with self.assertRaises(ValueError):
                    train_repair_velocity(values, alpha=.5, epochs=1, learning_rate=.01)
            model.assert_not_called()

    def test_rejects_overlaps_duplicates_and_bad_parameters(self):
        data = records()
        val = next(r for r in data if r.split == "val")
        train = next(r for r in data if r.split == "train")
        variants = (data + (train,), data + (replace(val, parent_id=train.parent_id),),
                    data + (replace(val, source_id=train.source_id),),
                    data + (replace(val, split="unknown"),),
                    data + (replace(val, mode="unknown"),),
                    data + (replace(val, replica=-1),),
                    data + (replace(val, parent_id=""),), data + (object(),))
        for variant in variants:
            with self.subTest(variant=variant[-1]), self.assertRaises(ValueError):
                train_repair_velocity(variant, alpha=.5, epochs=1, learning_rate=.01)
        for kwargs in (dict(alpha=-.1), dict(alpha=float("nan")), dict(epochs=0),
                       dict(epochs=True), dict(learning_rate=0), dict(patience=0),
                       dict(seed=True), dict(parameters=[0]*13)):
            options = dict(alpha=.5, epochs=1, learning_rate=.01)
            options.update(kwargs)
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                train_repair_velocity(data, **options)
        malformed = replace(train, mode="repair")
        with self.assertRaises(ValueError):
            train_repair_velocity(tuple(malformed if r is train else r for r in data),
                                  alpha=.5, epochs=1, learning_rate=.01)

    def test_input_isolation_and_numerical_failure(self):
        data = records()
        params = [0.0] * 14
        original = data[0].sample
        result = train_repair_velocity(data, alpha=.5, epochs=2, learning_rate=.01, parameters=params)
        self.assertEqual(params, [0.0] * 14)
        self.assertEqual(data[0].sample, original)
        params[0] = 99
        self.assertNotEqual(result.best_parameters[0], 99)
        original.condition.data["mode"] = "changed"
        self.assertNotEqual(data[0].sample.condition.data["mode"], "changed")
        with self.assertRaises(ValueError):
            train_repair_velocity(data, alpha=.5, epochs=20, learning_rate=1e308)

    def test_early_stop_keeps_first_best_on_plateau(self):
        data = records()
        result = train_repair_velocity(data, alpha=.5, epochs=100, learning_rate=1e-300, patience=2)
        self.assertEqual(result.best_epoch, 0)
        self.assertEqual(len(result.val_loss), 3)
        self.assertEqual(result.best_parameters, (0.0,) * 14)


if __name__ == "__main__":
    unittest.main()
