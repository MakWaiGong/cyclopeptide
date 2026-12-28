import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))

import hashlib
import unittest
from dataclasses import FrozenInstanceError, replace

from ringweave.chemistry.expansion import Atom, AtomGraph, Bond
from ringweave.flow.split_scoped_loading import ManifestEntry
from ringweave.flow.training_data import LabeledStructure
from ringweave.flow.scoped_verified_bytes import ByteDeclaration, load_verified_bytes


def example(source, parent):
    graph = AtomGraph((Atom(0, 'u', 'a', 'C', 0, '', '', 'T'),
                       Atom(1, 'u', 'b', 'N', 0, '', '', 'T'),
                       Atom(2, 'u', 'c', 'O', 0, '', '', 'T')),
                      (Bond(0, 1, 1.0, 'unit', 'unit'),))
    return LabeledStructure(source, parent, graph, [[10, 1, 0], [12, 3, 0]],
                            [0, 1], [[0, 0, 0], [1, 2, 3], [4, 5, 6]], [0, 2])


def declaration(source, raw):
    return ByteDeclaration(source, len(raw), hashlib.sha256(raw).hexdigest())


class VerifiedBytesTests(unittest.TestCase):
    def setUp(self):
        self.manifest = (ManifestEntry('tr', 'p1', 'train'),
                         ManifestEntry('hidden', 'p3', 'test'),
                         ManifestEntry('va', 'p2', 'val'))
        self.raw = {'tr': b'train-content', 'va': b'valid-content', 'hidden': b'test-secret'}
        self.declarations = tuple(declaration(e.source_id, self.raw[e.source_id])
                                  for e in self.manifest)
        self.objects = {'tr': example('tr', 'p1'), 'va': example('va', 'p2')}
        self.events = []

    def fetch(self, source):
        self.events.append(('fetch', source))
        if source == 'hidden':
            raise AssertionError('test requested')
        return self.raw[source]

    def parse(self, raw):
        self.events.append(('parse', raw))
        if raw is self.raw['tr']:
            return self.objects['tr']
        if raw is self.raw['va']:
            return self.objects['va']
        raise AssertionError('unexpected byte object')

    def load(self, **changes):
        args = dict(manifest=self.manifest, declarations=self.declarations,
                    authorized_splits=('train', 'val'), max_sources=3,
                    max_one=100, max_total=200, fetch_bytes=self.fetch,
                    parse_bytes=self.parse)
        args.update(changes)
        return load_verified_bytes(**args)

    def rejected_before_callbacks(self, **changes):
        with self.assertRaises(ValueError):
            self.load(**changes)
        self.assertEqual(self.events, [])

    def test_success_two_phases_exact_bytes_and_selection(self):
        result = self.load()
        self.assertEqual([r.metadata.source_id for r in result], ['tr', 'va'])
        self.assertEqual([e[0] for e in self.events], ['fetch', 'fetch', 'parse', 'parse'])
        self.assertEqual([e[1] for e in self.events[:2]], ['tr', 'va'])
        self.assertIs(self.events[2][1], self.raw['tr'])
        self.assertIs(self.events[3][1], self.raw['va'])
        self.assertEqual(result[0].sha256, self.declarations[0].sha256)
        self.assertEqual(result[0].byte_length, len(self.raw['tr']))
        self.assertEqual(result[0].structure.source_id, 'tr')
        with self.assertRaises(FrozenInstanceError):
            result[0].sha256 = 'x'
        self.events.clear()
        self.assertEqual(len(self.load(authorized_splits=('val',))), 1)
        self.assertEqual(self.events[0], ('fetch', 'va'))

    def test_whole_manifest_preflight(self):
        bad = (list(self.manifest),
               self.manifest + (ManifestEntry('tr', 'different', 'test'),),
               self.manifest + (ManifestEntry('new', 'p1', 'test'),),
               self.manifest + (ManifestEntry('new', 'p4', 'invalid'),))
        for manifest in bad:
            with self.subTest(manifest=manifest):
                self.rejected_before_callbacks(manifest=manifest, max_sources=20)
        for splits in ((), ('test',), 'train', ('train', 'bad')):
            with self.subTest(splits=splits):
                self.rejected_before_callbacks(authorized_splits=splits)

    def test_authorization_generator_never_iterated(self):
        consumed = []
        def splits():
            consumed.append(True)
            yield 'train'
        self.rejected_before_callbacks(authorized_splits=splits())
        self.assertEqual(consumed, [])
        for value in (['train', 'val', 'train'], {'train'}, ('train', 7)):
            self.rejected_before_callbacks(authorized_splits=value)
        self.assertEqual(len(self.load(authorized_splits=frozenset({'train'}))), 1)

    def test_oversized_declarations_are_rejected_before_iteration(self):
        # Invalid objects cannot be inspected when the count is already wrong.
        declarations = self.declarations + (object(),) * 10000
        self.rejected_before_callbacks(declarations=declarations)

    def test_declarations_complete_valid_and_unique(self):
        d = self.declarations
        bad = (list(d), d[:-1], d + (d[0],), (d[0], d[1], d[0]),
               d + (declaration('extra', b'x'),),
               d[:-1] + (replace(d[-1], sha256='A' * 64),),
               d[:-1] + (replace(d[-1], sha256='0' * 63),),
               d[:-1] + (replace(d[-1], byte_length=True),),
               d[:-1] + (replace(d[-1], byte_length=-1),),
               d[:-1] + (object(),))
        for declarations in bad:
            with self.subTest(declarations=declarations):
                self.rejected_before_callbacks(declarations=declarations)
        # An invalid test declaration also fails without fetching any body.
        bad_test = (d[0], replace(d[1], sha256='bad'), d[2])
        self.rejected_before_callbacks(declarations=bad_test)

    def test_limits_and_callbacks_preflight(self):
        for changes in ({'max_sources': 2}, {'max_sources': True}, {'max_one': 0},
                        {'max_total': -1}, {'max_total': True}, {'max_one': 1},
                        {'max_total': len(self.raw['tr'])}, {'fetch_bytes': None},
                        {'parse_bytes': None}):
            with self.subTest(changes=changes):
                self.rejected_before_callbacks(**changes)
        selected = len(self.raw['tr']) + len(self.raw['va'])
        self.assertEqual(len(self.load(max_total=selected, max_one=len(self.raw['tr']))), 2)

    def test_wrong_bytes_or_type_prevents_all_parsing(self):
        for wrong in (b'X' * len(self.raw['va']), b'bad', bytearray(self.raw['va']),
                      self.raw['tr']):
            self.events.clear()
            def fetch(source):
                value = self.fetch(source)
                return wrong if source == 'va' else value
            with self.subTest(wrong=wrong), self.assertRaises(ValueError):
                self.load(fetch_bytes=fetch)
            self.assertEqual(self.events, [('fetch', 'tr'), ('fetch', 'va')])

    def test_swap_same_size_fails_before_parser(self):
        self.assertEqual(len(self.raw['tr']), len(self.raw['va']))
        def swapped(source):
            self.events.append(('fetch', source))
            return self.raw['va' if source == 'tr' else 'tr']
        with self.assertRaises(ValueError):
            self.load(fetch_bytes=swapped)
        self.assertEqual(self.events, [('fetch', 'tr')])

    def test_parser_identity_types_and_snapshot_validation(self):
        for replacement in (replace(self.objects['tr'], source_id='va'),
                            replace(self.objects['tr'], parent_id='wrong'),
                            replace(self.objects['tr'], endpoint=[[1, 2, 3]]),
                            object()):
            self.events.clear()
            def parser(raw):
                self.events.append(('parse', raw))
                return replacement
            with self.subTest(replacement=replacement), self.assertRaises(ValueError):
                self.load(parse_bytes=parser)
            self.assertEqual([e[0] for e in self.events], ['fetch', 'fetch', 'parse'])

    def test_parser_failure_has_prior_irreversible_effects(self):
        def parser(raw):
            self.events.append(('parse', raw))
            if raw is self.raw['va']:
                raise RuntimeError('external parser failure')
            return self.objects['tr']
        result = None
        with self.assertRaisesRegex(RuntimeError, 'external parser failure'):
            result = self.load(parse_bytes=parser)
        self.assertIsNone(result)
        self.assertEqual([e[0] for e in self.events], ['fetch', 'fetch', 'parse', 'parse'])

    def test_snapshot_isolated_before_next_parser_and_on_access(self):
        def parser(raw):
            obj = self.parse(raw)
            if raw is self.raw['va']:
                self.objects['tr'].endpoint[0][0] = 999
                self.objects['tr'].target_coordinates[0][0] = 999
            return obj
        result = self.load(parse_bytes=parser)
        a = result[0].structure
        self.assertEqual(a.endpoint[0][0], 0.0)
        self.assertEqual(a.target_coordinates[0][0], 10.0)
        self.assertIsNot(a, result[0].structure)
        self.assertIsNot(a.graph, result[0].structure.graph)
        self.assertIsNot(a.graph, self.objects['tr'].graph)

    def test_mutable_float_subclass_is_rejected_without_conversion(self):
        class MutableFloat(float):
            def __new__(cls):
                obj = super().__new__(cls, 1.0)
                obj.current = 1.0
                obj.conversions = 0
                return obj
            def __float__(self):
                self.conversions += 1
                return self.current
            def __deepcopy__(self, memo):
                return self
        order = MutableFloat()
        obj = self.objects['tr']
        bond = replace(obj.graph.bonds[0], order=order)
        self.objects['tr'] = replace(obj, graph=replace(obj.graph, bonds=(bond,)))
        result = None
        with self.assertRaises(ValueError):
            result = self.load()
        self.assertIsNone(result)
        self.assertEqual(order.conversions, 0)
        order.current = 2.0
        self.assertEqual([event[0] for event in self.events], ['fetch', 'fetch', 'parse'])

    def test_graph_orders_are_independent_exact_floats(self):
        first = self.objects['tr']
        bond = replace(first.graph.bonds[0], order=1)
        self.objects['tr'] = replace(first, graph=replace(first.graph, bonds=(bond,)))
        result = self.load()
        self.assertIs(type(result[0].structure.graph.bonds[0].order), float)
        object.__setattr__(bond, 'order', 2.0)
        self.assertEqual(result[0].structure.graph.bonds[0].order, 1.0)
        self.assertIsNot(result[0].structure.graph.bonds[0], bond)

    def test_empty_and_empty_bytes(self):
        self.assertEqual(self.load(manifest=(), declarations=()), ())
        self.assertEqual(self.events, [])
        empty = b''
        entry = ManifestEntry('tr', 'p1', 'train')
        got = self.load(manifest=(entry,), declarations=(declaration('tr', empty),),
                        fetch_bytes=lambda source: empty,
                        parse_bytes=lambda raw: self.objects['tr'])
        self.assertEqual(got[0].byte_length, 0)


if __name__ == '__main__':
    unittest.main()
