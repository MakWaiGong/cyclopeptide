"""Synthetic topology validator wiring, not molecular validity validation."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from cyclopeptide.chemistry.mutation import add_bridge, remove_bridge
from cyclopeptide.chemistry.subgraph import Edge, Endpoint, Unit, UnitGraph
from cyclopeptide.chemistry.topology import analyze_topology


class TopologyAdmissionTests(unittest.TestCase):
    def test_add_ring_and_refuse_to_open_it(self):
        units = tuple(Unit(str(i), 'R', '', ('l', 'r')) for i in range(3))
        path = UnitGraph(units, (Edge(Endpoint('0', 'r'), Endpoint('1', 'l'), 'link'),
                                 Edge(Endpoint('1', 'r'), Endpoint('2', 'l'), 'link')))
        closing = Edge(Endpoint('2', 'r'), Endpoint('0', 'l'), 'link')
        compatible = lambda *args: True  # toy stub; no chemistry is checked
        admitted = lambda graph: analyze_topology(graph).admitted
        self.assertFalse(admitted(path))
        cyclic = add_bridge(path, closing, compatibility=compatible, validate_graph=admitted).graph
        self.assertTrue(admitted(cyclic))
        with self.assertRaisesRegex(ValueError, 'whole-graph'):
            remove_bridge(cyclic, closing, compatibility=compatible, validate_graph=admitted)
        self.assertFalse(admitted(path))


if __name__ == '__main__':
    unittest.main()
