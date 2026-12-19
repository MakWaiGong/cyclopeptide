"""Synthetic training on fixed graphs; not a scientific benchmark."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from cyclopeptide.chemistry.expansion import AtomTemplate, TemplateBond, UnitTemplate, expand_units
from cyclopeptide.chemistry.subgraph import Unit, UnitGraph
from cyclopeptide.flow.core import integrate
from cyclopeptide.flow.graph_velocity import GraphConditionalVelocity
from cyclopeptide.flow.training_data import LabeledStructure, build_training_pairs


class GraphTrainingIntegrationTests(unittest.TestCase):
    def test_both_tasks_interoperate_with_graph_conditioned_flow(self):
        template = UnitTemplate('R', (AtomTemplate('a', 'C'), AtomTemplate('b', 'N')),
                                (TemplateBond('a', 'b', 1),), (), '')
        graph = expand_units(UnitGraph((Unit('u', 'R', '', ()),), ()), {('R', ''): template}, {})
        example = LabeledStructure('sample', 'complex', graph, ((2, 2, 0),), (0,),
                                   ((0, 0, 0), (1, 0, 0)), (0,))
        pairs = build_training_pairs([example], {'train': ['complex'], 'val': [], 'test': []},
                                     seed=9, replicas=2)
        samples = [p.sample for p in pairs if p.split == 'train']
        model = GraphConditionalVelocity()
        before, _ = model.loss_and_gradient(samples)
        for _ in range(15):
            model.step(samples, .01)
        after, _ = model.loss_and_gradient(samples)
        self.assertLess(after, before)
        self.assertEqual({p.mode for p in pairs}, {'glob', 'repair'})
        result = integrate(samples[0].start, samples[0].condition, model, 4)
        self.assertEqual(len(result), len(graph.atoms))


if __name__ == '__main__':
    unittest.main()
