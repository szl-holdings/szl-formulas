# SPDX-License-Identifier: Apache-2.0
"""Synthetic real-domain EML checks without importing the package or model."""

import ast
from decimal import (Context, Decimal, Inexact, Rounded, ROUND_DOWN, ROUND_UP,
                     ROUND_HALF_EVEN, localcontext)
import importlib.util
import json
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "torch-ext/szl_formulas/eml_research.py"
SPEC = importlib.util.spec_from_file_location("eml_standalone", SOURCE)
eml = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(eml)


class EMLContextInvariance(unittest.TestCase):
    def test_exact_input_boundary_not_rounded_into_admission(self):
        over = ["100.000000000000000000000000000001",
                "-100.000000000000000000000000000001"]
        for rounding in (ROUND_DOWN, ROUND_UP):
            with localcontext(Context(prec=2, rounding=rounding)):
                result = eml.witness("e", ["100", "-100", *over])
            self.assertEqual([r.get("reason") for r in result["observations"]],
                             [None, None, "INPUT_OUT_OF_RANGE", "INPUT_OUT_OF_RANGE"])

    def test_hostile_ambient_context_does_not_change_report_or_flags(self):
        expected = eml.fixture()
        for rounding in (ROUND_DOWN, ROUND_UP):
            with self.subTest(rounding=rounding), localcontext() as ambient:
                ambient.prec = 2
                ambient.Emin = -2
                ambient.Emax = 2
                ambient.rounding = rounding
                ambient.capitals = 0
                ambient.clamp = 1
                ambient.traps[Inexact] = True
                ambient.traps[Rounded] = True
                ambient.clear_flags()
                actual = eml.fixture()
                self.assertFalse(any(ambient.flags.values()))
                self.assertEqual(json.dumps(actual, sort_keys=True),
                                 json.dumps(expected, sort_keys=True))

    def test_caller_flags_unchanged_even_on_refusal(self):
        with localcontext(Context(prec=1, rounding=ROUND_DOWN)) as ambient:
            ambient.clear_flags()
            report = eml.witness("e", ["100.0000000000000000001", "garbage"])
            self.assertFalse(any(ambient.flags.values()))
        self.assertEqual([r["reason"] for r in report["observations"]],
                         ["INPUT_OUT_OF_RANGE", "INPUT_NOT_CANONICAL_DECIMAL"])

    def test_math_value_references_independent_literal_constants(self):
        controls = [
            ("exp", "0", "1"),
            ("exp", "1", "2.7182818284590452353602874713526624977572470937"),
            ("exp", "-1", "0.3678794411714423215955237701614608674458111310"),
            ("e", "99", "2.7182818284590452353602874713526624977572470937"),
            ("ln", "1", "0"),
            ("ln", "2", "0.6931471805599453094172321214581765680755001344"),
            ("ln", "0.125", "-2.0794415416798359282516963643745297042265004031"),
        ]
        with localcontext(Context(prec=48, rounding=ROUND_HALF_EVEN, Emin=-100, Emax=100)):
            for op, argument, known in controls:
                with self.subTest(op=op, argument=argument):
                    actual = eml._evaluate(eml.compile_known(op), Decimal(argument))
                    self.assertLessEqual(abs(actual - Decimal(known)), Decimal("1e-44"))
                    self.assertEqual(eml.witness(op, [argument])["state"], "SAMPLED_NUMERIC_MATCH")

    def test_refusal_boundaries_count_and_no_raw_values(self):
        samples = ["0", "-1", "1", "1e-12", "garbage"]
        result = eml.witness("ln", samples)
        self.assertEqual(result["state"], "PARTIAL_REFUSAL")
        self.assertEqual((result["samples_total"], result["samples_matching"],
                          result["samples_refused"]), (5, 1, 4))
        self.assertEqual([r.get("reason") for r in result["observations"]],
                         ["REAL_LOG_DOMAIN_REFUSED", "REAL_LOG_DOMAIN_REFUSED",
                          None, "NODE_MAGNITUDE_LIMIT", "INPUT_NOT_CANONICAL_DECIMAL"])
        for row in result["observations"]:
            self.assertNotIn("input", row)
            self.assertNotIn("value", row)
            self.assertNotIn("garbage", str(row))
        self.assertEqual(eml.witness("exp", ["51"])["observations"][0]["reason"],
                         "EXPONENT_ARGUMENT_LIMIT")

    def test_structure_does_not_accept_subclasses_or_evaluate_aliases(self):
        class Alias(str):
            pass
        class TupleAlias(tuple):
            pass
        class Bomb:
            def __eq__(self, _other):
                raise AssertionError("untrusted equality evaluated")
        for bad in ((Alias("one"),), TupleAlias(("one",)), (Bomb(),),
                    ("var", Alias("x")), ("eml", ("one",), TupleAlias(("one",)))):
            with self.subTest(bad=type(bad)):
                with self.assertRaises(eml.EMLDomainError) as ex:
                    eml._structure(bad)
                self.assertEqual(ex.exception.code, "TREE_SCHEMA_INVALID")
        class SamplesAlias(list):
            def __len__(self):
                raise AssertionError("untrusted list length evaluated")
        with self.assertRaises(eml.EMLDomainError) as ex:
            eml.witness("e", SamplesAlias(["0"]))
        self.assertEqual(ex.exception.code, "SAMPLE_COUNT_INVALID")

    def test_locked_namespace_static_and_no_promotion(self):
        # Parse the exact package source, never import unrelated formula modules.
        module = ast.parse((SOURCE.parent / "__init__.py").read_text())
        assignments = {n.targets[0].id: n.value for n in module.body
                       if isinstance(n, ast.Assign) and len(n.targets) == 1
                       and isinstance(n.targets[0], ast.Name)}
        ids = assignments["LOCKED_PROVEN_FORMULA_IDS"]
        self.assertEqual(ast.literal_eval(ids.args[0]),
                         {"F1", "F4", "F7", "F11", "F12", "F18", "F19", "F22"})
        self.assertEqual(ast.literal_eval(assignments["LOCKED_PROVEN_COUNT"]), 8)
        for report in eml.fixture().values():
            self.assertFalse(report["analytic_identity_proven_here"])
            self.assertFalse(report["lean_proof_verified"])
            self.assertFalse(report["source_issuer_verified"])
            self.assertFalse(report["production_qualified"])
            self.assertFalse(report["trained_model"])
            self.assertEqual(report["execution_authority"], "NONE")
            self.assertEqual(report["numeric_precision_digits"], 48)

    def test_equivalent_decimal_spellings_match_without_asserting_identity_pin(self):
        data = eml.witness("exp", ["1", "1.00", "1e0", "10e-1"])
        self.assertEqual(data["samples_matching"], 4)
        self.assertEqual(len({r["absolute_error"] for r in data["observations"]}), 1)
        self.assertEqual(len(data["tree_sha3_256"]), 64)

if __name__ == "__main__":
    unittest.main()
