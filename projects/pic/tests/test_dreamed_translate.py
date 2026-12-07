"""DreamED -> EPDE text translation and structural comparison.

Run: python -m unittest discover -s projects/pic/tests -p 'test_dreamed_translate.py' -v
"""
from __future__ import annotations
import sys
import unittest
from pathlib import Path

APP = Path(__file__).resolve().parents[1] / 'app'
sys.path.insert(0, str(APP))

from support.discovery_lab.dreamed_translate import (
    coeff_error, equation_epde, structural_compare)


class TranslateTests(unittest.TestCase):
    def test_diffusion(self):
        self.assertEqual(
            equation_epde("u_t", {"u_xx": 0.12}),
            "0.12 * d^2u/dx1^2{power: 1.0} = du/dx0{power: 1.0}")

    def test_products_powers_and_variable_coefficients(self):
        self.assertEqual(
            equation_epde("u_t", {"u*u_x": -1.0, "x^2*u_xx": 0.07}),
            "-1.0 * u{power: 1.0} * du/dx1{power: 1.0} + "
            "0.07 * x{power: 2.0, dim: 1.0} * d^2u/dx1^2{power: 1.0} = du/dx0{power: 1.0}")

    def test_division_and_trig(self):
        self.assertEqual(
            equation_epde("u_t", {"u_x/x": -2.0, "u_x*sin(2*t)": -0.2}),
            "-2.0 * du/dx1{power: 1.0} * x{power: -1.0, dim: 1.0} + "
            "-0.2 * du/dx1{power: 1.0} * sin{power: 1.0, freq: 2.0, dim: 0.0} = du/dx0{power: 1.0}")

    def test_constant_and_second_order_target(self):
        self.assertEqual(
            equation_epde("u_tt", {"u": -1.69, "1": 0.5}),
            "-1.69 * u{power: 1.0} + 0.5 = d^2u/dx0^2{power: 1.0}")

    def test_unsupported_sin_of_field(self):
        self.assertIsNone(equation_epde("u_t", {"sin(u)": 1.0}))

    def test_factor_order_and_cos1_canonicalised(self):
        truth = {"target": "u_t", "terms": {"u_x*sin(2*t)": -0.2, "cos(1*t)": 0.3}}
        comp = structural_compare("u_t", ["sin(2*t)*u_x", "cos(t)"], truth)
        self.assertTrue(comp["terms_exact"])
        fitted = {"sin(2*t)*u_x": -0.21, "cos(t)": 0.3}
        self.assertAlmostEqual(coeff_error(fitted, truth), 0.01 / (0.2**2 + 0.3**2) ** 0.5)


if __name__ == "__main__":
    unittest.main()
