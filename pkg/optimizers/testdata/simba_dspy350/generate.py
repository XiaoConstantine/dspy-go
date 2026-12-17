#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = ["dspy==3.5.0", "numpy==2.5.5"]
# ///
"""Record how upstream DSPy 3.5.0 SIMBA decides, as facts Go compares against.

Every value comes from running upstream code: the nested helpers of
SIMBA.compile rebuilt from its code objects, the simba_utils strategies called
directly, or a real compile of a synthetic student that never calls a model.
Hooks read only distributions, inputs, and counts, never which random draw was
made, so no fact depends on reproducing Python's random streams.

    uv run generate.py
"""

import functools
import importlib.metadata
import inspect
import json
import logging
import random
import sys
import types
from pathlib import Path
from unittest.mock import patch

import dspy
import dspy.teleprompt.simba as simba
import dspy.teleprompt.simba_utils as utils

assert importlib.metadata.version("dspy") == "3.5.0", importlib.metadata.version("dspy")
logging.disable(logging.CRITICAL)

# Per-example scores of three rollouts. Bucket statistics are all distinct, so
# the expected order does not depend on sort stability.
TABLE = [[1, 0, 0], [1, 1, 0], [0.5, 0.5, 0.5], [1, 0.5, 0], [0.8, 0.2, 0.2], [0, 0, 0]]


def score(example_id, rollout, tag):
    if tag is not None:  # A proposal: distinct, deterministic minibatch scores.
        return ((tag * 7 + example_id * 3) % 5) / 4
    row = TABLE[example_id] if example_id < len(TABLE) else [0.5, 0.5, 0.5]
    return row[rollout or 0]


class Student(dspy.Module):
    def __init__(self, demos=0):
        super().__init__()
        self.first = dspy.Predict("q -> a")
        self.second = dspy.Predict("q -> a")
        for predictor in (self.first, self.second):
            predictor.demos = [dspy.Example(q=f"d{i}", a="x") for i in range(demos)]

    def forward(self, id):
        value = score(id, self.get_lm().kwargs.get("rollout_id"), getattr(self, "cand_tag", None))
        dspy.settings.trace.append((self.first, {"q": id}, {"a": value}))
        dspy.settings.trace.append((self.second, {"q": id}, {"a": value}))
        return dspy.Prediction(a=value)


def metric(_, prediction):
    return float(prediction.a)


def compile_frame():
    frame = sys._getframe()
    while frame and not (frame.f_code.co_name == "compile" and frame.f_code.co_filename.endswith("simba.py")):
        frame = frame.f_back
    return frame


class Recorder:
    def __init__(self):
        self.samples = []  # (step, program_idxs, scores, temperature) per softmax_sample.
        self.strategies = []  # Compile locals at each strategy call.
        self.runs = 0
        self.registered = None  # Programs in the pool besides the baseline, at final validation.
        self.validated = None  # Source of each program validated on the full trainset.
        self.winners_argmax = []
        self.tag = 0


def run(seed, steps, trainset_size, bsize, num_candidates, max_demos=4, demos=0):
    rec = Recorder()

    class RecordingRandom(random.Random):
        def choices(self, population, weights=None, **kwargs):
            sampler = sys._getframe(1).f_locals
            rec.samples.append((compile_frame().f_locals["batch_idx"], list(population),
                                [float(s) for s in sampler["scores"]], sampler["temperature"]))
            return super().choices(population, weights=weights, **kwargs)

    def check_winner(local):
        # Compile locals hold the previous step's candidates and scores until it
        # builds new ones, which happens only after this step's strategies run.
        winners = local.get("winning_programs", [])
        if "candidate_scores" not in local or not local["candidate_scores"] or len(winners) - 1 <= len(rec.winners_argmax):
            return
        scores, candidates = local["candidate_scores"], local["system_candidates"]
        rec.winners_argmax.append(winners[-1].cand_tag == candidates[scores.index(max(scores))].cand_tag)

    original_call = dspy.Parallel.__call__

    def parallel_call(self, exec_pairs, *args, **kwargs):
        local = compile_frame().f_locals
        rec.runs += len(exec_pairs)
        step = local.get("batch_idx")
        if "candidate_programs" in local:
            rec.registered = len(local["programs"]) - 1
            steps = {s["tag"]: s["step"] for s in rec.strategies}
            rec.validated = [steps[p.cand_tag] if hasattr(p, "cand_tag") else "baseline" for p in local["candidate_programs"]]
            check_winner(local)
        elif not any(s["step"] == step for s in rec.strategies):
            check_winner(local)
        return original_call(self, exec_pairs, *args, **kwargs)

    def wrap(strategy):
        @functools.wraps(strategy)
        def recorded(bucket, system, **kwargs):
            local = compile_frame().f_locals
            rec.tag += 1
            system.cand_tag = rec.tag
            rec.strategies.append({
                "tag": rec.tag,
                "step": local["batch_idx"],
                "batch": list(local["batch_indices"]),
                "bucket_ids": [b[0]["example"].id for b, _ in local["buckets"]],
                "num_demos": local["num_demos"],
                "max_demos_tmp": local["max_demos_tmp"],
                # Demos the proposal lost before the strategy runs, observed on
                # its predictors. Step-0 parents are the baseline, which holds
                # `demos` per predictor.
                "removed": [demos - len(p.demos) for _, p in system.named_predictors()],
            })
            return strategy(bucket, system, **kwargs)
        return recorded

    trainset = [dspy.Example(id=i, answer=1).with_inputs("id") for i in range(trainset_size)]
    student = Student(demos)
    student.set_lm(dspy.LM("openai/test"))
    optimizer = dspy.SIMBA(metric=metric, bsize=bsize, num_candidates=num_candidates, max_steps=steps,
                           max_demos=max_demos, num_threads=1)
    optimizer.strategies = [wrap(s) for s in optimizer.strategies]
    with patch.object(simba, "random", types.SimpleNamespace(Random=RecordingRandom)), \
            patch.object(dspy.Parallel, "__call__", parallel_call), \
            patch.object(utils.dspy.Predict, "__call__") as advice:
        advice.return_value.module_advice = {"first": "ADVICE", "second": "ADVICE"}
        optimizer.compile(student, trainset=trainset, seed=seed)
    return rec


def compile_helpers(programs, program_scores):
    """Rebuild SIMBA.compile's nested helpers over the given pool."""
    code = inspect.unwrap(simba.SIMBA.compile).__code__
    nested = {c.co_name: c for c in code.co_consts if inspect.iscode(c)}
    cells = {"programs": types.CellType(programs), "program_scores": types.CellType(program_scores)}

    def build(name):
        fn = types.FunctionType(nested[name], simba.__dict__, name, None,
                                tuple(cells[v] for v in nested[name].co_freevars))
        cells[name] = types.CellType(fn)
        return fn

    build("calc_average_score")
    return build("top_k_plus_baseline"), build("softmax_sample")


def bucket_entry(example_id, value, trace):
    return {"score": value, "trace": trace, "example": dspy.Example(id=example_id, a=1).with_inputs("id"),
            "prediction": dspy.Prediction(a=value), "output_metadata": {}}


def strategy_kwargs(system, p10, p90):
    names = dict(system.named_predictors())
    return {"predictor2name": {id(p): n for n, p in names.items()}, "name2predictor": names,
            "batch_10p_score": p10, "batch_90p_score": p90, "prompt_model": None}


class ThreePredictors(dspy.Module):
    def __init__(self):
        super().__init__()
        self.first, self.second, self.third = (dspy.Predict("q -> a") for _ in range(3))


def demo_added(good, bad, p10, p90):
    system = ThreePredictors()
    bucket = [bucket_entry(0, good, [(system.first, {"q": "x"}, {"a": "y"})]), bucket_entry(0, bad, [])]
    return bool(utils.append_a_demo(100_000)(bucket, system, **strategy_kwargs(system, p10, p90)))


def rule_result(good, bad, p10, p90):
    """Whether feedback was requested, and how many predictors it rewrote."""
    system = ThreePredictors()
    trace = [(system.first, {"q": "x"}, {"a": "y"}), (system.second, {"q": "y"}, {"a": "z"})]
    bucket = [bucket_entry(0, good, list(trace)), bucket_entry(0, bad, list(trace))]
    with patch.object(utils.dspy.Predict, "__call__") as advice:
        advice.return_value.module_advice = {"first": "ADVICE", "second": "ADVICE"}
        applied = utils.append_a_rule(bucket, system, **strategy_kwargs(system, p10, p90))
        changed = sum(p.signature.instructions.endswith("ADVICE") for _, p in system.named_predictors())
        return bool(applied) and advice.call_count > 0, changed


def facts():
    out = []

    def fact(id, behavior, description, inputs, python):
        out.append({"id": id, "behavior": behavior, "description": description, "inputs": inputs, "python": python})

    # Parent sampling.
    pool = [[], [0.9], [0.5], [0.7], [0.95], [0.2], [0.8]]
    programs = [types.SimpleNamespace(simba_idx=i) for i in range(len(pool))]
    top_k, softmax_sample = compile_helpers(programs, dict(enumerate(pool)))
    fact("parent_pool_top_k_plus_baseline", "parent sampling",
         "Candidate parents: the k best mean scores, with the baseline replacing the last.",
         {"scores": pool, "k": 3}, top_k(3))

    class Weights(random.Random):
        def choices(self, population, weights=None, **kwargs):
            self.weights = weights
            return super().choices(population, weights=weights, **kwargs)

    rng = Weights(0)
    softmax_sample(rng, [4, 1, 0], 0.2)
    fact("parent_sampling_probabilities", "parent sampling",
         "Probability of each parent for mean scores 0.95, 0.9, and the baseline's 0 at temperature 0.2.",
         {"scores": [0.95, 0.9, 0.0], "temperature": 0.2, "tolerance": 0.01}, [float(w) for w in rng.weights])

    rec = run(seed=0, steps=3, trainset_size=6, bsize=6, num_candidates=3)
    temps = [sorted({t for step, _, _, t in rec.samples if step == s}) for s in range(3)]
    assert all(len(t) == 1 for t in temps), temps
    fact("parent_temperature_by_step", "parent sampling",
         "Softmax temperature used to sample parents in steps 0, 1, and 2 with the default 0.2.",
         {"temperature": 0.2, "steps": 3}, [t[0] for t in temps])
    baseline = {scores[programs.index(0)] for step, programs, scores, _ in rec.samples if step > 0 and 0 in programs}
    assert len(baseline) == 1, baseline
    fact("baseline_search_score", "parent sampling",
         "Score the baseline has as a parent after step 0, when its real mean is that of TABLE column 0.",
         {"table": TABLE}, baseline.pop())

    # Evidence and buckets.
    rec = run(seed=0, steps=1, trainset_size=6, bsize=6, num_candidates=3)
    fact("bucket_order", "evidence and buckets",
         "Example order of the step's buckets: max-to-min gap, then max, then max-to-average gap, descending.",
         {"table": TABLE}, rec.strategies[0]["bucket_ids"])
    fact("programs_registered_one_step", "candidate registration",
         "Programs added to the parent pool by one step with num_candidates=3.",
         {"num_candidates": 3, "batch_size": 6}, rec.registered)
    fact("program_runs_one_step", "evidence and buckets",
         "Program executions in a one-step compile: evidence, candidates, final validation.",
         {"num_candidates": 3, "batch_size": 6, "trainset": 6}, rec.runs)

    # Percentile gates, called directly with fixed buckets.
    for id, good, bad, p10, p90, description in [
        ("demo_gate_below_absolute_threshold", 0.3, 0.0, 0.2, 0.9, "A demo from a 0.3-score trace when the batch's 10th percentile is 0.2."),
        ("demo_gate_at_batch_10th_percentile", 1.0, 0.0, 1.0, 1.0, "A demo from a 1.0-score trace when the batch's 10th percentile is also 1.0."),
    ]:
        fact(id, "percentile gates", description, {"good": good, "bad": bad, "p10": p10, "p90": p90}, demo_added(good, bad, p10, p90))
    for id, good, bad, p10, p90, description in [
        ("rule_gate_contrast", 1.0, 0.0, 0.0, 1.0, "Feedback from a 1.0 and a 0.0 trace of one example."),
        ("rule_gate_equal_scores", 0.5, 0.5, 0.2, 0.9, "Feedback from two 0.5 traces of one example (no gap)."),
        ("rule_gate_bad_at_batch_90th_percentile", 1.0, 0.95, 0.0, 0.9, "Feedback when the worse trace (0.95) is above the batch's 90th percentile."),
    ]:
        fact(id, "percentile gates", description, {"good": good, "bad": bad, "p10": p10, "p90": p90}, rule_result(good, bad, p10, p90)[0])

    # Demo removal before a proposal, observed on the proposal's predictors.
    def removed(demos, max_demos=4, seeds=5):
        return [r for seed in range(seeds) for s in run(seed=seed, steps=1, trainset_size=6, bsize=6, num_candidates=3,
                                                        max_demos=max_demos, demos=demos).strategies for r in s["removed"]]
    fact("demos_dropped_at_cap", "demo removal",
         "A proposal from predictors holding max_demos=4 demos always loses at least one.",
         {"max_demos": 4, "demos": 4}, min(removed(4)) >= 1)
    below = removed(2, seeds=50)
    fact("mean_demos_removed_below_cap", "demo removal",
         f"Mean demos a predictor holding 2 of max_demos=4 loses per proposal, over {len(below)} observations.",
         {"max_demos": 4, "demos": 2}, sum(below) / len(below))
    fact("demos_dropped_when_max_demos_zero", "demo removal",
         "Proposals still lose demos when max_demos=0 (DSPy then divides by 3).",
         {"max_demos": 0, "demos": 3}, min(removed(3, max_demos=0)) >= 1)

    # Predictor-local demos and rules.
    system = ThreePredictors()
    trace = [(system.first, {"q": "a"}, {"a": "1"}), (system.first, {"q": "b"}, {"a": "2"}), (system.second, {"q": "c"}, {"a": "3"})]
    utils.append_a_demo(100_000)([bucket_entry(0, 1.0, trace)], system, **strategy_kwargs(system, 0.0, 1.0))
    fact("demo_per_predictor_from_last_call", "predictor-local generation",
         "Demos appended for a trace with two calls of first, one of second, and none of third.",
         {"trace": [["first", "a", "1"], ["first", "b", "2"], ["second", "c", "3"]]},
         {n: [{k: v for k, v in d.items() if k != "augmented"} for d in p.demos] for n, p in system.named_predictors()})
    fact("rule_predictors_rewritten", "predictor-local generation",
         "Predictors whose instructions change when feedback names first and second.",
         {"good": 1.0, "bad": 0.0}, rule_result(1.0, 0.0, 0.0, 1.0)[1])

    # Minibatches.
    covered = []
    for seed in range(20):
        batches = {}
        for s in run(seed=seed, steps=2, trainset_size=8, bsize=4, num_candidates=2).strategies:
            batches[s["step"]] = s["batch"]
        covered.append(len(set(batches[0]) | set(batches[1])) == 8)
    fact("two_minibatches_cover_trainset", "minibatch selection",
         "Two steps with batch size 4 see all 8 examples, for every seed tried.",
         {"trainset": 8, "batch_size": 4, "seeds": 20}, all(covered))

    # Selection.
    winners = [w for seed in range(3) for w in run(seed=seed, steps=4, trainset_size=6, bsize=3, num_candidates=3).winners_argmax]
    assert len(winners) == 12, winners
    fact("minibatch_winner_is_argmax", "terminal selection",
         "Each step's winner is the proposal with the highest minibatch score.", {"steps": 4}, all(winners))
    rec = run(seed=0, steps=8, trainset_size=6, bsize=3, num_candidates=3)
    fact("validated_winner_steps", "terminal selection",
         "Programs scored on the whole trainset in an 8-step compile: the baseline or the step whose minibatch winner it is.",
         {"steps": 8, "num_candidates": 3, "trainset": 6, "batch_size": 3}, rec.validated)
    return out


if __name__ == "__main__":
    # Reproduce the Go rollout/deployment test's independent call counts.
    with patch.object(sys.modules[__name__], "score", return_value=1.0):
        for batch, steps, k, expected in [(1, 3, 3, 36), (2, 1, 3, 22), (6, 1, 3, 54),
                                          (4, 5, 2, 118), (3, 8, 3, 168), (5, 7, 2, 193)]:
            actual = run(0, steps, 6, batch, k).runs
            assert actual == expected, (batch, steps, k, actual, expected)

    # dspy.Parallel prints progress to stdout, so write the file directly.
    with open(Path(__file__).with_name("facts.json"), "w") as f:
        json.dump({"dspy_version": importlib.metadata.version("dspy"), "facts": facts()}, f, indent=2)
        f.write("\n")
