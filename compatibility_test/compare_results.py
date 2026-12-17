#!/usr/bin/env python3
# /// script
# dependencies = [
#     "dspy-ai>=2.4.0",
#     "google-generativeai>=0.3.0",
#     "numpy>=1.21.0",
# ]
# ///
"""
Results Comparison Script
Analyzes and compares the results from both Python DSPy and Go dspy-go implementations
"""

import json
import math
import sys
from typing import Dict, Any, Optional


# Held-out scores closer than this count as similar, everywhere in the report.
SCORE_TOLERANCE = 0.1

# Settings each run must report, with equal values on both sides. These are the
# keys dspy_comparison.py and go_comparison.go emit for each optimizer.
CONFIG_KEYS = {
    "bootstrap_fewshot": ["max_bootstrapped_demos"],
    "mipro": ["num_trials", "max_bootstrapped_demos"],
    "simba": ["batch_size", "max_steps", "num_candidates", "sampling_temperature"],
}


def record_problems(side: str, record: Any) -> list:
    """Why a run's record cannot be compared, or an empty list."""
    if not isinstance(record, dict) or not record:
        return [f"{side}: no result"]
    problems = []
    if "error" in record:
        problems.append(f"{side}: run failed: {record['error']}")
    score = record.get("average_score")
    if isinstance(score, bool) or not isinstance(score, (int, float)) or not math.isfinite(score):
        problems.append(f"{side}: average_score is missing or not a finite number: {score!r}")
    return problems


def score_diff(py: Any, go: Any) -> Optional[float]:
    """Go's score minus Python's, or None when either record is unusable."""
    if record_problems("python", py) or record_problems("go", go):
        return None
    return go["average_score"] - py["average_score"]


def show(value: Any, suffix: str = "") -> str:
    return f"{value:.3f}{suffix}" if isinstance(value, (int, float)) and not isinstance(value, bool) else "N/A"


class ResultsComparator:
    """Compares results from Python DSPy and Go dspy-go implementations"""

    def __init__(self, python_results_file: str, go_results_file: str):
        self.python_results = self._load_results(python_results_file)
        self.go_results = self._load_results(go_results_file)

    def _load_results(self, filename: str) -> Optional[Dict[str, Any]]:
        """Load results from JSON file"""
        try:
            with open(filename, 'r') as f:
                return json.load(f)
        except FileNotFoundError:
            print(f"Warning: {filename} not found")
            return None
        except json.JSONDecodeError:
            print(f"Error: {filename} contains invalid JSON")
            return None

    @staticmethod
    def _compatibility(py: Dict[str, Any], go: Dict[str, Any], config_keys: list) -> Dict[str, Any]:
        """Derive compatibility from what both runs report instead of asserting it.

        A failed run, a missing or non-finite score, or a setting that either
        side omits makes the pair incompatible: nothing shows they agree.
        """
        problems = record_problems("python", py) + record_problems("go", go)
        py, go = py if isinstance(py, dict) else {}, go if isinstance(go, dict) else {}
        mismatches = {
            key: {"python": py.get(key), "go": go.get(key)}
            for key in config_keys
            if key not in py or key not in go or py[key] != go[key]
        }
        score_similar = not problems and abs(go["average_score"] - py["average_score"]) < SCORE_TOLERANCE
        return {
            "problems": problems,
            "score_similar": score_similar,
            "config_matches": not mismatches,
            "config_mismatches": mismatches,
        }

    def compare_bootstrap_fewshot(self) -> Dict[str, Any]:
        """Compare BootstrapFewShot results between implementations"""
        if not self.python_results or not self.go_results:
            return {"error": "Missing results files"}

        py_bootstrap = self.python_results.get("bootstrap_fewshot", {})
        go_bootstrap = self.go_results.get("bootstrap_fewshot", {})

        comparison = {
            "python": {
                "average_score": py_bootstrap.get("average_score"),
                "compilation_time": py_bootstrap.get("compilation_time", 0),
                "demonstrations": len(py_bootstrap.get("demonstrations", [])),
                "max_bootstrapped_demos": py_bootstrap.get("max_bootstrapped_demos", 0),
                "max_labeled_demos": py_bootstrap.get("max_labeled_demos", 0),
            },
            "go": {
                "average_score": go_bootstrap.get("average_score"),
                "compilation_time": go_bootstrap.get("compilation_time", 0),
                "demonstrations": len(go_bootstrap.get("demonstrations", [])),
                "max_bootstrapped_demos": go_bootstrap.get("max_bootstrapped_demos", 0),
            },
            "differences": {
                "score_diff": score_diff(py_bootstrap, go_bootstrap),
                "time_diff": go_bootstrap.get("compilation_time", 0) - py_bootstrap.get("compilation_time", 0),
                "demo_count_diff": len(go_bootstrap.get("demonstrations", [])) - len(py_bootstrap.get("demonstrations", [])),
            },
            "compatibility": self._compatibility(py_bootstrap, go_bootstrap, CONFIG_KEYS["bootstrap_fewshot"]),
        }

        return comparison

    def compare_mipro(self) -> Dict[str, Any]:
        """Compare MIPRO results between implementations"""
        if not self.python_results or not self.go_results:
            return {"error": "Missing results files"}

        py_mipro = self.python_results.get("mipro_v2", {})
        go_mipro = self.go_results.get("mipro", {})

        comparison = {
            "python": {
                "average_score": py_mipro.get("average_score"),
                "compilation_time": py_mipro.get("compilation_time", 0),
                "demonstrations": len(py_mipro.get("demonstrations", [])),
                "num_trials": py_mipro.get("num_trials", 0),
                "max_bootstrapped_demos": py_mipro.get("max_bootstrapped_demos", 0),
                "max_labeled_demos": py_mipro.get("max_labeled_demos", 0),
            },
            "go": {
                "average_score": go_mipro.get("average_score"),
                "compilation_time": go_mipro.get("compilation_time", 0),
                "demonstrations": len(go_mipro.get("demonstrations", [])),
                "num_trials": go_mipro.get("num_trials", 0),
                "max_bootstrapped_demos": go_mipro.get("max_bootstrapped_demos", 0),
            },
            "differences": {
                "score_diff": score_diff(py_mipro, go_mipro),
                "time_diff": go_mipro.get("compilation_time", 0) - py_mipro.get("compilation_time", 0),
                "demo_count_diff": len(go_mipro.get("demonstrations", [])) - len(py_mipro.get("demonstrations", [])),
            },
            "compatibility": self._compatibility(py_mipro, go_mipro, CONFIG_KEYS["mipro"]),
        }

        return comparison

    def compare_simba(self) -> Dict[str, Any]:
        """Compare SIMBA results between implementations"""
        if not self.python_results or not self.go_results:
            return {"error": "Missing results files"}

        py_simba = self.python_results.get("simba", {})
        go_simba = self.go_results.get("simba", {})

        comparison = {
            "python": {
                "average_score": py_simba.get("average_score"),
                "compilation_time": py_simba.get("compilation_time", 0),
                "demonstrations": len(py_simba.get("demonstrations", [])),
                "max_bootstrapped_demos": py_simba.get("max_bootstrapped_demos", 0),
                "max_labeled_demos": py_simba.get("max_labeled_demos", 0),
            },
            "go": {
                "average_score": go_simba.get("average_score"),
                "compilation_time": go_simba.get("compilation_time", 0),
                "demonstrations": len(go_simba.get("demonstrations", [])),
                "max_bootstrapped_demos": go_simba.get("max_bootstrapped_demos", 0),
            },
            "differences": {
                "score_diff": score_diff(py_simba, go_simba),
                "time_diff": go_simba.get("compilation_time", 0) - py_simba.get("compilation_time", 0),
                "demo_count_diff": len(go_simba.get("demonstrations", [])) - len(py_simba.get("demonstrations", [])),
            },
            "compatibility": self._compatibility(py_simba, go_simba, CONFIG_KEYS["simba"]),
            # Equal settings run the same search, not the same random draws.
            # pkg/optimizers/testdata/simba_dspy350 records the decisions Go
            # shares with DSPy 3.5.0 and the remaining differences.
            "known_differences": [
                "random draws differ; see pkg/optimizers/testdata/simba_dspy350/README.md for deliberate deviations",
            ],
        }

        return comparison

    def generate_compatibility_report(self) -> Dict[str, Any]:
        """Generate comprehensive compatibility report"""
        bootstrap_comparison = self.compare_bootstrap_fewshot()
        mipro_comparison = self.compare_mipro()
        simba_comparison = self.compare_simba()

        # Overall compatibility assessment
        # Only what these runs measure: matching reported settings and close
        # held-out scores. API signatures and algorithm behavior are not
        # measured here; SIMBA's are covered by the offline differential
        # fixtures in pkg/optimizers/testdata/simba_dspy350.
        def compatible(comparison: Dict[str, Any]) -> bool:
            check = comparison.get("compatibility", {})
            return bool(check.get("score_similar")) and bool(check.get("config_matches"))

        comparisons = [bootstrap_comparison, mipro_comparison, simba_comparison]
        overall_compatibility = {
            "bootstrap_fewshot_compatible": compatible(bootstrap_comparison),
            "mipro_compatible": compatible(mipro_comparison),
            "simba_compatible": compatible(simba_comparison),
            # The same criterion as each optimizer's score_similar.
            "score_differences_acceptable": all(c.get("compatibility", {}).get("score_similar", False) for c in comparisons),
        }

        report = {
            "compatibility_summary": overall_compatibility,
            "bootstrap_fewshot_comparison": bootstrap_comparison,
            "mipro_comparison": mipro_comparison,
            "simba_comparison": simba_comparison,
            "not_measured": ["api_signatures", "algorithm_behavior"],
            "recommendations": self._generate_recommendations(bootstrap_comparison, mipro_comparison, simba_comparison),
        }

        return report

    def _generate_recommendations(self, bootstrap_comp: Dict[str, Any], mipro_comp: Dict[str, Any], simba_comp: Dict[str, Any]) -> Dict[str, Any]:
        """Generate recommendations based on comparison results"""
        recommendations = {
            "critical_issues": [],
            "improvements": [],
            "validation_needed": [],
        }

        # Check for critical issues
        for name, comp in [("BootstrapFewShot", bootstrap_comp), ("MIPRO", mipro_comp), ("SIMBA", simba_comp)]:
            check = comp.get("compatibility", {})
            for problem in check.get("problems", ["no comparison"] if "error" in comp else []):
                recommendations["critical_issues"].append(f"{name} {problem}")
            if not check.get("problems") and "error" not in comp and not check.get("score_similar"):
                recommendations["critical_issues"].append(f"{name} score difference is not below {SCORE_TOLERANCE}")

        # Check for improvements
        if bootstrap_comp.get("go", {}).get("compilation_time", 0) > bootstrap_comp.get("python", {}).get("compilation_time", 0):
            recommendations["improvements"].append("Consider optimizing Go BootstrapFewShot compilation time")

        if mipro_comp.get("go", {}).get("compilation_time", 0) > mipro_comp.get("python", {}).get("compilation_time", 0):
            recommendations["improvements"].append("Consider optimizing Go MIPRO compilation time")

        if simba_comp.get("go", {}).get("compilation_time", 0) > simba_comp.get("python", {}).get("compilation_time", 0):
            recommendations["improvements"].append("Consider optimizing Go SIMBA compilation time")

        # Validation needed
        if bootstrap_comp.get("differences", {}).get("demo_count_diff", 0) != 0:
            recommendations["validation_needed"].append("Validate BootstrapFewShot demonstration generation")

        if mipro_comp.get("differences", {}).get("demo_count_diff", 0) != 0:
            recommendations["validation_needed"].append("Validate MIPRO demonstration generation")

        if simba_comp.get("differences", {}).get("demo_count_diff", 0) != 0:
            recommendations["validation_needed"].append("Validate SIMBA demonstration generation")

        return recommendations

    def print_report(self):
        """Print detailed compatibility report"""
        report = self.generate_compatibility_report()

        print("=" * 60)
        print("DSPy-Go Compatibility Report")
        print("=" * 60)

        # Compatibility Summary
        print("\n📊 COMPATIBILITY SUMMARY")
        print("-" * 30)
        summary = report["compatibility_summary"]
        for key, value in summary.items():
            status = "✅" if value else "❌"
            print(f"{status} {key.replace('_', ' ').title()}: {value}")

        # BootstrapFewShot Comparison
        print("\n🔄 BOOTSTRAP FEWSHOT COMPARISON")
        print("-" * 35)
        bootstrap = report["bootstrap_fewshot_comparison"]
        if "error" not in bootstrap:
            print(f"Python Score: {show(bootstrap['python']['average_score'])}")
            print(f"Go Score: {show(bootstrap['go']['average_score'])}")
            print(f"Difference: {show(bootstrap['differences']['score_diff'])}")
            print(f"Python Time: {bootstrap['python']['compilation_time']:.2f}s")
            print(f"Go Time: {bootstrap['go']['compilation_time']:.2f}s")
            print(f"Time Difference: {bootstrap['differences']['time_diff']:.2f}s")

        # MIPRO Comparison
        print("\n🎯 MIPRO COMPARISON")
        print("-" * 20)
        mipro = report["mipro_comparison"]
        if "error" not in mipro:
            print(f"Python Score: {show(mipro['python']['average_score'])}")
            print(f"Go Score: {show(mipro['go']['average_score'])}")
            print(f"Difference: {show(mipro['differences']['score_diff'])}")
            print(f"Python Time: {mipro['python']['compilation_time']:.2f}s")
            print(f"Go Time: {mipro['go']['compilation_time']:.2f}s")
            print(f"Time Difference: {mipro['differences']['time_diff']:.2f}s")

        # SIMBA Comparison
        print("\n🎯 SIMBA COMPARISON")
        print("-" * 20)
        simba = report["simba_comparison"]
        if "error" not in simba:
            print(f"Python Score: {show(simba['python']['average_score'])}")
            print(f"Go Score: {show(simba['go']['average_score'])}")
            print(f"Difference: {show(simba['differences']['score_diff'])}")
            print(f"Python Time: {simba['python']['compilation_time']:.2f}s")
            print(f"Go Time: {simba['go']['compilation_time']:.2f}s")
            print(f"Time Difference: {simba['differences']['time_diff']:.2f}s")

        # Recommendations
        print("\n💡 RECOMMENDATIONS")
        print("-" * 20)
        recs = report["recommendations"]

        if recs["critical_issues"]:
            print("🚨 Critical Issues:")
            for issue in recs["critical_issues"]:
                print(f"  - {issue}")

        if recs["improvements"]:
            print("⚡ Improvements:")
            for improvement in recs["improvements"]:
                print(f"  - {improvement}")

        if recs["validation_needed"]:
            print("🔍 Validation Needed:")
            for validation in recs["validation_needed"]:
                print(f"  - {validation}")

        print("\n" + "=" * 60)

    def save_report(self, filename: str = "compatibility_report.json"):
        """Save compatibility report to file"""
        report = self.generate_compatibility_report()
        with open(filename, 'w') as f:
            json.dump(report, f, indent=2)
        print(f"Compatibility report saved to {filename}")


def main():
    """Main function"""
    python_file = "dspy_comparison_results.json"
    go_file = "go_comparison_results.json"

    # Allow command line arguments
    if len(sys.argv) > 1:
        python_file = sys.argv[1]
    if len(sys.argv) > 2:
        go_file = sys.argv[2]

    # Create comparator and run analysis
    comparator = ResultsComparator(python_file, go_file)
    comparator.print_report()
    comparator.save_report()


if __name__ == "__main__":
    main()
