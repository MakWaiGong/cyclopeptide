"""Boundary and exception compatibility for the shared score-axis check."""
from fractions import Fraction
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from cyclopeptide.evolution.selection import Candidate
from cyclopeptide.scoring.contract import ProxyAssessment


class UnitIntervalContractTests(unittest.TestCase):
    def test_proxy_fraction_boundaries_on_each_axis(self):
        lower_out = Fraction(-1, 2**1075)
        lower_in = Fraction(1, 2**1075)
        upper_in = Fraction(2**54 - 1, 2**54)
        upper_out = Fraction(2**54 + 1, 2**54)
        self.assertLess(lower_out, 0)
        self.assertGreater(upper_out, 1)
        self.assertEqual(float(lower_out), 0.0)
        self.assertEqual(float(upper_out), 1.0)
        self.assertGreater(lower_in, 0)
        self.assertLess(upper_in, 1)
        valid = ((Fraction(0), 0.0), (lower_in, 0.0), (0.1, 0.1),
                 (Fraction(1, 10), 0.1), (upper_in, 1.0), (Fraction(1), 1.0))
        for axis in ('interface', 'geometry'):
            for value, expected in valid:
                with self.subTest(axis=axis, valid=value):
                    axes = {'interface': Fraction(1, 2), 'geometry': Fraction(1, 2)}
                    axes[axis] = value
                    proxy = ProxyAssessment(**axes)
                    self.assertIs(type(getattr(proxy, axis)), float)
                    self.assertEqual(getattr(proxy, axis), expected)
            for label, value in (('below', lower_out), ('above', upper_out)):
                with self.subTest(axis=axis, invalid=label):
                    axes = {'interface': .5, 'geometry': .5}
                    axes[axis] = value
                    with self.assertRaises(ValueError) as raised:
                        ProxyAssessment(**axes)
                    self.assertEqual(str(raised.exception),
                                     f'{axis} must be a finite real in [0, 1]')

    def test_proxy_rejects_boolean_non_real_and_nonfinite_values(self):
        for axis in ('interface', 'geometry'):
            for value in (True, False, '0.5', float('nan'), float('inf'), -float('inf')):
                with self.subTest(axis=axis, value=value):
                    axes = {'interface': .5, 'geometry': .5}
                    axes[axis] = value
                    with self.assertRaises(ValueError) as raised:
                        ProxyAssessment(**axes)
                    self.assertEqual(str(raised.exception),
                                     f'{axis} must be a finite real in [0, 1]')

    def test_custom_real_type_errors_are_normalized_without_catching_interrupts(self):
        class BrokenComparison(float):
            def __ge__(self, other):
                raise TypeError('broken comparison')

        class BrokenFloat(float):
            def __float__(self):
                raise TypeError('broken conversion')

        class InterruptedFloat(float):
            def __float__(self):
                raise KeyboardInterrupt()

        class FailedFloat(float):
            def __float__(self):
                raise RuntimeError('unexpected conversion failure')

        wrappers = ((lambda value: Candidate('g', 'x', value, .5),
                     'interface must be a finite real number in [0, 1]'),
                    (lambda value: ProxyAssessment(value, .5),
                     'interface must be a finite real in [0, 1]'))
        for make, message in wrappers:
            for value in (BrokenComparison(.5), BrokenFloat(.5)):
                with self.subTest(wrapper=message, value_type=type(value).__name__):
                    with self.assertRaises(ValueError) as raised:
                        make(value)
                    self.assertEqual(str(raised.exception), message)
                    self.assertIsNone(raised.exception.__cause__)
            with self.assertRaises(KeyboardInterrupt):
                make(InterruptedFloat(.5))
            with self.assertRaisesRegex(RuntimeError, 'unexpected conversion failure'):
                make(FailedFloat(.5))


if __name__ == '__main__':
    unittest.main()
