"""[RW-BRIDGE] Synthetic wiring checks only. No training or binding claims."""
from dataclasses import replace
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

try:
    import torch
except ImportError:
    torch = None

from unit.test_joint_catalog import synthetic_library
from ringweave.chemistry.subgraph import Endpoint, Seam
from ringweave.data.joint_catalog import BACKBONE_SOURCE, HT_SOURCE, build_explicit_joint_catalog
from ringweave.data.records import DataValidationError
from ringweave.evolution.search import GenerationPlan
from ringweave.scoring.contract import ChemistryAssessment, ProxyAssessment, ScoreContext

if torch is not None:
    from ringweave.evolution.joint_crossover import CrossoverPlan, crossover_attempts, crossover_repair
    from ringweave.evolution.joint_search import JointEndpointCandidate, run_joint_search
    from ringweave.models.torch_joint_flow import TorchJointFlow


@unittest.skipIf(torch is None, 'requires PyTorch')
class CrossoverTests(unittest.TestCase):
    def setUp(self):
        self.catalog = build_explicit_joint_catalog(
            synthetic_library(), residue_codes=('ALA', 'CYS', 'GLY'), min_residues=2, max_residues=5)
        self.layout = self.catalog.layout
        self.base = self.parent((0, 2, 1))
        self.donor = self.parent((2, 1, 0, 2))
        # [RW-BRIDGE] 换入两个构件。原基底末位从第 3 位移到第 4 位。
        self.plan = CrossoverPlan(
            remove=frozenset({'residue:1'}), take=frozenset({'residue:1', 'residue:2'}),
            seams=(Seam(Endpoint('residue:0', 'C'), Endpoint('residue:1', 'N'), BACKBONE_SOURCE),
                   Seam(Endpoint('residue:2', 'N'), Endpoint('residue:2', 'C'), BACKBONE_SOURCE)),
            order=(('base', 'residue:0'), ('donor', 'residue:1'),
                   ('donor', 'residue:2'), ('base', 'residue:2')),
            initial_x=torch.full((self.layout.num_atom_slots, 3), -1.),
            context=dict(target_coordinates=torch.zeros(1, 3),
                         target_elements=torch.zeros(1, dtype=torch.long),
                         target_residues=torch.zeros(1, dtype=torch.long),
                         interface_mask=torch.ones(1, dtype=torch.bool)),
            seed=1, max_step=.5, max_model_calls=4)

    def parent(self, codes, closure=0):
        tokens = codes + (self.layout.pad_token,) * (self.layout.max_residues - len(codes)) + (closure,)
        d = self.catalog.decode_endpoint(tokens)
        coords = tuple((float(i), 2., 3.) for i in range(len(d.graph.atoms)))
        return JointEndpointCandidate(d.graph, coords, self.layout.fingerprint(), tokens,
                                      d.slot_indices, d.residue_codes, d.closure,
                                      'glob', 'angstrom', 'synthetic')

    def test_moved_atoms_ghosts_and_evidence(self):
        result = crossover_repair(self.catalog, self.base, self.donor, self.plan)
        self.assertEqual(result.child_tokens.tolist(), [0, 1, 0, 1, 3, 0])
        evidence = json.loads(result.metadata)
        self.assertEqual(evidence['unit_order'], ['u0', 'u2', 'u3', 'u1'])
        mask = result.context['retained_mask']
        self.assertTrue((result.initial_x[~mask] == -1.).all())
        self.assertTrue((self.plan.initial_x == -1.).all())
        self.assertNotIn('retained_mask', self.plan.context)
        expected = {}
        for a in self.base.graph.atoms:
            if a.unit != 'residue:1':
                pos = 0 if a.unit == 'residue:0' else 3
                slot = pos * len(self.layout.atom_keys) + self.layout.atom_keys.index((a.unit_template, a.name))
                expected[slot] = list(self.base.coords[a.index])
        self.assertEqual({i: result.initial_x[i].tolist() for i in mask.nonzero().flatten().tolist()}, expected)

    def test_ss_closure_tracks_new_position(self):
        base = self.parent((1, 2, 1), self.layout.closure_choices.index(('SS', 0, 2)))
        spec = crossover_repair(self.catalog, base, self.donor, self.plan)
        self.assertEqual(self.layout.closure_choices[spec.child_tokens[-1].item()], ('SS', 0, 3))

    def test_rejects_bad_inputs(self):
        for plan in (replace(self.plan, order=self.plan.order[::-1]),
                     replace(self.plan, order=self.plan.order[:-1]),
                     replace(self.plan, initial_x=self.plan.initial_x[:-1]),
                     replace(self.plan, seams=self.plan.seams[:1]),
                     replace(self.plan, seams=(replace(self.plan.seams[0], rule=HT_SOURCE),
                                               self.plan.seams[1]))):
            with self.assertRaises((ValueError, DataValidationError)):
                crossover_repair(self.catalog, self.base, self.donor, plan)
        with self.assertRaisesRegex(ValueError, 'frame'):
            crossover_repair(self.catalog, self.base, replace(self.donor, coordinate_frame='other'), self.plan)

    def test_search_uses_crossed_child(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(13)
            model = TorchJointFlow(self.catalog, hidden=4, num_target_elements=1, num_target_residues=1,
                                   coordinate_scale=5., length_eps=1e-6, area_eps=1e-6, volume_eps=1e-6)
        model.bind_target_encoding(target_elements={'C': 0}, target_residues={'GLY': 0})
        def choose(generation, parents, number):
            self.assertEqual(parents, (self.base, self.donor))
            return self.plan
        # [RW-BRIDGE] 这里是接入搜索的调用示例，评分只用测试替身。
        result = run_joint_search(
            (self.base, self.donor), catalog=self.catalog, model=model,
            context=ScoreContext(b'target', 'v1', 'angstrom', 'chem', 'proxy', {}),
            coordinate_frame='synthetic', score_affecting_extra=b'test',
            make_attempt=crossover_attempts(self.catalog, choose),
            plan=lambda g, pop: GenerationPlan((), tuple(((p.candidate,), .5) for p in pop)),
            generations=1, population_target=2, parent_target=2, max_attempts=1,
            max_completed_scores=1, max_initial_evaluations=2,
            chemistry=lambda *args: ChemistryAssessment(True),
            proxy=lambda *args: ProxyAssessment(.7, .6))
        attempt, = result.attempts
        self.assertEqual(attempt.mode, 'repair')
        self.assertEqual(attempt.candidate.tokens, (0, 1, 0, 1, 3, 0))
        self.assertEqual(attempt.sample.events, ())
        self.assertEqual(result.search.score_calls, 1)


if __name__ == '__main__':
    unittest.main()
