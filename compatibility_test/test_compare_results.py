"""Tests for compare_results.py. Run: python3 -m unittest test_compare_results"""

import ast
import json
import math
import re
import tempfile
import unittest
from pathlib import Path

from compare_results import CONFIG_KEYS, SCORE_TOLERANCE, ResultsComparator

HERE = Path(__file__).parent
SETTINGS = {
    "bootstrap_fewshot": {"max_bootstrapped_demos": 4},
    "mipro": {"num_trials": 5, "max_bootstrapped_demos": 3},
    "simba": {"batch_size": 4, "max_steps": 6, "num_candidates": 4, "sampling_temperature": 0.2},
}


def results(score=0.6, **overrides):
    """A record for each optimizer; overrides replace one optimizer's record."""
    out = {name: {"average_score": score, **SETTINGS[name]} for name in SETTINGS}
    out.update(overrides)
    return out


def report(python, go):
    with tempfile.TemporaryDirectory() as tmp:
        files = []
        for name, data in [("py.json", python), ("go.json", go)]:
            path = Path(tmp, name)
            # allow_nan writes NaN/Infinity, which json.load reads back.
            path.write_text(json.dumps(data, allow_nan=True))
            files.append(str(path))
        return ResultsComparator(*files).generate_compatibility_report()


def go_side(**simba):
    return results(simba=simba)


def py_side():
    data = results()
    data["mipro_v2"] = data.pop("mipro")  # The Python runner's key for MIPRO.
    return data


class CompareResultsTest(unittest.TestCase):
    def test_matching_runs_are_compatible(self):
        summary = report(py_side(), go_side(average_score=0.6, **SETTINGS["simba"]))["compatibility_summary"]
        self.assertTrue(all(summary.values()), summary)

    def test_unusable_go_records_are_rejected(self):
        for name, record in [
            ("missing score", {**SETTINGS["simba"]}),
            ("failed run", {"error": "boom", **SETTINGS["simba"]}),
            ("failed run with a score", {"error": "boom", "average_score": 0.6, **SETTINGS["simba"]}),
            ("NaN score", {"average_score": math.nan, **SETTINGS["simba"]}),
            ("infinite score", {"average_score": math.inf, **SETTINGS["simba"]}),
            ("string score", {"average_score": "0.6", **SETTINGS["simba"]}),
            ("boolean score", {"average_score": True, **SETTINGS["simba"]}),
            ("no record", {}),
        ]:
            with self.subTest(name):
                out = report(py_side(), go_side(**record))
                self.assertFalse(out["compatibility_summary"]["simba_compatible"])
                self.assertFalse(out["compatibility_summary"]["score_differences_acceptable"])
                self.assertTrue(out["simba_comparison"]["compatibility"]["problems"])
                self.assertTrue(any(i.startswith("SIMBA go:") for i in out["recommendations"]["critical_issues"]))

    def test_two_failed_runs_do_not_match(self):
        python = py_side()
        python["simba"] = {"error": "boom"}
        out = report(python, go_side(error="boom"))
        self.assertFalse(out["compatibility_summary"]["simba_compatible"])

    def test_one_score_threshold_everywhere(self):
        # 0.15 used to pass the summary's 0.2 threshold while failing 0.1.
        for diff, similar in [(SCORE_TOLERANCE / 2, True), (0.15, False), (-0.15, False)]:
            with self.subTest(diff=diff):
                out = report(py_side(), go_side(average_score=0.6 + diff, **SETTINGS["simba"]))
                self.assertEqual(similar, out["simba_comparison"]["compatibility"]["score_similar"])
                self.assertEqual(similar, out["compatibility_summary"]["score_differences_acceptable"])
                self.assertEqual(similar, out["compatibility_summary"]["simba_compatible"])
                issues = [i for i in out["recommendations"]["critical_issues"] if i.startswith("SIMBA")]
                self.assertEqual(not similar, bool(issues), issues)

    def test_settings_must_match(self):
        out = report(py_side(), go_side(average_score=0.6, **{**SETTINGS["simba"], "batch_size": 2}))
        self.assertFalse(out["compatibility_summary"]["simba_compatible"])
        self.assertEqual({"batch_size"}, set(out["simba_comparison"]["compatibility"]["config_mismatches"]))


def python_emitted_keys(function):
    """Keys of the `results = {...}` literal in a dspy_comparison.py method."""
    tree = ast.parse((HERE / "dspy_comparison.py").read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == function:
            for stmt in ast.walk(node):
                if isinstance(stmt, ast.Assign) and getattr(stmt.targets[0], "id", None) == "results" and isinstance(stmt.value, ast.Dict):
                    return {k.value for k in stmt.value.keys}
    raise AssertionError(f"no results literal in {function}")


def go_emitted_keys(function):
    """Keys of the `results := map[string]interface{}{...}` literal in a go_comparison.go method."""
    source = (HERE / "go_comparison.go").read_text()
    body = source[source.index(f") {function}(ctx"):]
    literal = body[body.index("results := map[string]interface{}{"):]
    literal = literal[:literal.index("\n\t}\n")]
    return set(re.findall(r'^\t\t"(\w+)":', literal, re.M))


class EmittedKeysTest(unittest.TestCase):
    def test_both_runners_emit_every_compared_key(self):
        for name, py_function, go_function in [
            ("bootstrap_fewshot", "test_bootstrap_fewshot", "TestBootstrapFewShot"),
            ("mipro", "test_mipro_v2", "TestMIPRO"),
            ("simba", "test_simba", "TestSIMBA"),
        ]:
            with self.subTest(name):
                required = set(CONFIG_KEYS[name]) | {"average_score"}
                self.assertLessEqual(required, python_emitted_keys(py_function))
                self.assertLessEqual(required, go_emitted_keys(go_function))


if __name__ == "__main__":
    unittest.main()
