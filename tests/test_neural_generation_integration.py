"""Synthetic interface integration only: no training or molecular claims.

The three one-carbon "residues", coordinates, target, distance parameters and
untrained neural weights are deliberately artificial; RDKit admission is a
limited valence screen, not evidence that this is a real peptide or binder.
"""
import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

try:
    from rdkit import Chem as rdkit
except ImportError:
    rdkit = None
try:
    import torch
except ImportError:
    torch = None

from cyclopeptide.chemistry.admission import admit_unit_graph
from cyclopeptide.chemistry.atom_lineage import crossover_with_atom_mapping
from cyclopeptide.chemistry.expansion import AtomTemplate, UnitTemplate
from cyclopeptide.chemistry.subgraph import Edge, Endpoint, Seam, Unit, UnitGraph
from cyclopeptide.chemistry.topology import analyze_topology
from cyclopeptide.evolution.generation import CandidateFailure, Individual, Proposal, run_generation
from cyclopeptide.evolution.selection import Candidate
from cyclopeptide.flow.core import FlowCondition, integrate, repair_initial
from cyclopeptide.flow.placement import PlacementProblem, place_fragment
from cyclopeptide.scoring.geometry import GeometryParameters, score_geometry


def ring(prefix, template='T'):
    units = tuple(Unit(f'{prefix}{i}', template, '', ('l', 'r')) for i in range(3))
    edges = tuple(Edge(Endpoint(f'{prefix}{i}', 'r'),
                       Endpoint(f'{prefix}{(i + 1) % 3}', 'l'), 'single')
                  for i in range(3))
    return UnitGraph(units, edges)


def compatible(a, a_port, b, b_port, rule):
    # Explicit toy rules, including both orientations of a seam.
    return (a.template == b.template == 'T' and rule == 'single'
            and {a_port, b_port} == {'l', 'r'})


@unittest.skipIf(torch is None or rdkit is None, 'requires optional PyTorch and RDKit')
class SyntheticNeuralGenerationIntegrationTests(unittest.TestCase):
    def test_crossover_admission_placement_flow_scoring_and_selection(self):
        from cyclopeptide.flow.torch_adapter import TorchVelocityAdapter
        from cyclopeptide.flow.torch_velocity import TorchAtomVelocity

        base, donor = ring('a'), ring('b')
        templates = {('T', ''): UnitTemplate('T', (AtomTemplate('x', 'C'),), (),
                                               (('l', 'x'), ('r', 'x')), '')}
        orders = {'single': 1}
        admit = lambda graph: admit_unit_graph(graph, templates, orders, compatibility=compatible)
        self.assertTrue(admit(base).admitted)
        path = UnitGraph(base.units, base.edges[:-1])
        self.assertFalse(analyze_topology(path).admitted)
        rejected = admit(path)
        self.assertFalse(rejected.admitted)
        self.assertEqual(rejected.reason, 'topology_rejected')
        self.assertIsNone(rejected.chemistry)  # failed before RDKit
        invalid_valence = admit_unit_graph(base, templates, {'single': 3},
                                           compatibility=compatible)
        self.assertFalse(invalid_valence.admitted)
        self.assertEqual(invalid_valence.reason, 'chemistry_rejected')
        self.assertTrue(invalid_valence.topology.admitted)
        self.assertIn('sanitize', {issue.code for issue in invalid_valence.chemistry.errors})

        seams = (Seam(Endpoint('a0', 'r'), Endpoint('b1', 'l'), 'single'),
                 Seam(Endpoint('a2', 'l'), Endpoint('b1', 'r'), 'single'))
        parent_coords = ((0., 0., 0.), (1., 0., 0.), (0.5, 0.866, 0.))
        target = ((0.5, 2.5, 0.5),)
        params = GeometryParameters(2., 1., 1., 1., 1., 1., 1., 1., 1.)
        # Isolate RNG effects and use a real randomly initialized, untrained model.
        with torch.random.fork_rng():
            torch.manual_seed(17)
            model = TorchAtomVelocity(1, 1, hidden=8).double()
        adapter = TorchVelocityAdapter(model, element_types={'C': 0}, bond_types={1.: 0})
        elite = Individual(Candidate('elite', 'pose', .1, .1), b'fixed elite')
        artifacts = {}
        score_counts = {}

        def propose(parents, attempt):
            self.assertEqual(parents, (elite,))
            if attempt == 1:
                failure = admit(path)
                if not failure.admitted:
                    raise CandidateFailure(failure.reason)
            if attempt in (3, 5):
                return artifacts['good' if attempt == 3 else 'bad']
            if attempt == 4:
                # Isolated endpoint failure tests the run's failure bookkeeping.
                return artifacts.setdefault('bad', Proposal('bad-score', 'pose',
                                                            b'fail-mode:' + artifacts['good'].identity))

            checked = []
            def validate(graph):
                result = admit(graph)
                checked.append(result)
                return result.admitted

            crossed = crossover_with_atom_mapping(base, donor, frozenset({'a1'}),
                frozenset({'b1'}), seams, templates, orders,
                compatibility=compatible, validate_graph=validate)
            self.assertEqual(len(checked), 1)
            evidence = checked[0]
            self.assertTrue(evidence.admitted)
            self.assertEqual(evidence.reason, 'admitted')
            self.assertTrue(evidence.topology.connected)
            self.assertEqual(evidence.topology.inter_unit_cycle_rank, 1)
            self.assertTrue(evidence.chemistry.valid)
            self.assertIn('implicit_hydrogens', {issue.code for issue in evidence.chemistry.warnings})
            self.assertEqual(evidence.atoms, crossed.child_atoms)
            self.assertEqual(dict(crossed.inherited_pairs), {0: 0, 1: 2})

            inherited = tuple(parent_coords[p] for _, p in crossed.inherited_pairs)
            placement = place_fragment(PlacementProblem(
                inherited=inherited, initial_new=((1.5, 1.5, 0.),),
                seam=((0, 0, 1.), (0, 1, 1.)), shape=(), target=target,
                contact=(), seam_weight=1., shape_weight=1., contact_weight=1.))
            self.assertLess(placement.final_loss, placement.initial_loss)
            self.assertEqual(placement.inherited_coordinates, inherited)
            start = repair_initial(parent_coords, len(crossed.child_atoms.atoms),
                dict(crossed.inherited_pairs), {2: placement.new_coordinates[0]},
                {2: (0., 0., 0.)})
            for child, source in crossed.inherited_pairs:
                self.assertEqual(start[child], parent_coords[source])
            condition = FlowCondition(crossed.child_atoms, {
                'mode': 'repair', 'target_coordinates': target, 'interface_indices': (0,),
                'retained_indices': tuple(child for child, _ in crossed.inherited_pairs),
                'retained_coordinates': inherited,
            })
            end = integrate(start, condition, adapter, 2, method='euler')
            self.assertEqual(len(end), len(crossed.child_atoms.atoms))
            self.assertTrue(all(math.isfinite(v) for point in end for v in point))
            self.assertTrue(any(end[i] != start[i] for i, _ in crossed.inherited_pairs),
                            'inherited atoms are initial hints, not frozen')
            bonds = tuple((bond.first, bond.second, 1.) for bond in crossed.child_atoms.bonds)
            # Identity includes every fixed scoring input, not a canonical molecular identity.
            identity = repr((crossed.child_atoms, end, target, bonds, params)).encode('utf8')
            artifacts['endpoint'] = (end, bonds)
            artifacts['good'] = Proposal('synthetic-child', 'pose', identity)
            return artifacts['good']

        def score(proposal):
            score_counts[proposal.key] = score_counts.get(proposal.key, 0) + 1
            if proposal.graph_key == 'bad-score':
                raise CandidateFailure('synthetic endpoint failure')
            end, bonds = artifacts['endpoint']
            result = score_geometry(end, target, bonds, params)
            self.assertEqual(result.parameters, params)
            self.assertEqual(result.bond.count, len(bonds))
            self.assertTrue(all(math.isfinite(x) for x in (result.interface, result.geometry,
                                                           result.interface_penalty, result.geometry_penalty)))
            return result.interface, result.geometry

        result = run_generation([elite], [elite], [([elite.candidate], .5)],
            population_target=2, parent_target=1, max_attempts=5, max_completed_scores=2,
            propose=propose, score=score)
        self.assertEqual([attempt.status for attempt in result.attempts],
                         ['proposal_failed', 'scored', 'duplicate', 'score_failed', 'duplicate'])
        self.assertEqual(result.attempts[0].detail, 'topology_rejected')
        self.assertEqual(result.attempts[3].detail, 'synthetic endpoint failure')
        self.assertEqual(result.score_calls, 2)
        self.assertEqual(score_counts, {('synthetic-child', 'pose'): 1, ('bad-score', 'pose'): 1})
        self.assertEqual(len(result.offspring), 1)
        self.assertIs(result.population[0], elite)
        self.assertIs(result.population[1], result.offspring[0])
        self.assertEqual(result.shortage, 0)
        self.assertEqual(result.stop_reason, 'attempt_limit')


if __name__ == '__main__':
    unittest.main()
