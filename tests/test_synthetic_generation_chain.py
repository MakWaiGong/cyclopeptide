"""Small synthetic integration exercise, NOT a molecular benchmark."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from cyclopeptide.chemistry.expansion import AtomTemplate, UnitTemplate, expand_units
from cyclopeptide.chemistry.mutation import replace_unit
from cyclopeptide.chemistry.subgraph import Edge, Endpoint, Unit, UnitGraph
from cyclopeptide.evolution.generation import Individual, Proposal, run_generation
from cyclopeptide.evolution.selection import Candidate
from cyclopeptide.flow import FlowCondition, integrate
from cyclopeptide.flow.trainable import LinearConditionalVelocity, TrainingSample
from cyclopeptide.scoring.geometry import GeometryParameters, score_geometry


class SyntheticGenerationChainTests(unittest.TestCase):
    def test_mutation_expansion_flow_scoring_and_retention(self):
        # This deliberately tiny two-point setup is not chemically meaningful.
        parent = UnitGraph((Unit('a', 'A', '', ('p',)), Unit('b', 'B', '', ('p',))),
                           (Edge(Endpoint('a', 'p'), Endpoint('b', 'p'), 'link'),))
        templates = {(name, ''): UnitTemplate(name, (AtomTemplate('x', 'C'),), (), (('p', 'x'),))
                     for name in ('A', 'B', 'C')}
        params = GeometryParameters(2, 1, 1, 1, 1, 1, 1, 1, 1)
        velocity = LinearConditionalVelocity(parameters=(0, 0, 0, 0))
        condition = FlowCondition(parent, {'target_coordinates': ((0, 3, 0),)})
        synthetic = TrainingSample(((0, 0, 0), (1, 0, 0)),
                                   ((0, 1, 0), (1, 1, 0)), .5, condition)
        before, _ = velocity.loss_and_gradient([synthetic])
        for _ in range(10):
            velocity.step([synthetic], .05)
        after, _ = velocity.loss_and_gradient([synthetic])
        self.assertLess(after, before)
        initial = Individual(Candidate('parent', 'pose', .2, .2), b'parent-pose')
        payloads = {}

        def propose(parents, attempt):
            self.assertEqual(parents, (initial,))
            graph = replace_unit(parent, Unit('b', 'C', '', ('p',)),
                                 compatibility=lambda *a: True,
                                 validate_graph=lambda g: len(g.units) == 2).graph
            atoms = expand_units(graph, templates, {'link': 1})
            start = ((0, 0, 0), (1, 0, 0))
            end = integrate(start, FlowCondition(graph, {'target_coordinates': ((0, 3, 0),)}),
                            velocity, 4)
            self.assertEqual(len(atoms.atoms), len(end))
            bonds = tuple((b.first, b.second, 1.0) for b in atoms.bonds)
            # Identity is explicit in this test; real identity needs canonicalization
            # and a frozen scoring context, neither is supplied by these modules.
            identity = repr((graph, end, params)).encode('utf8')
            payloads[identity] = (end, bonds)
            return Proposal('child', 'pose', identity)

        def score(proposal):
            coordinates, bonds = payloads[proposal.identity]
            result = score_geometry(coordinates, ((0, 3, 0),), bonds, params)
            return result.interface, result.geometry

        result = run_generation([initial], [initial], [([initial.candidate], .5)],
                                population_target=2, parent_target=1, max_attempts=2,
                                max_completed_scores=1, propose=propose, score=score)
        self.assertEqual((result.score_calls, len(result.offspring), result.shortage), (1, 1, 0))
        self.assertIs(result.population[0], initial)
        self.assertEqual(result.population[1].key, ('child', 'pose'))


if __name__ == '__main__':
    unittest.main()
