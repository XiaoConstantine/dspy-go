# SIMBA against DSPy 3.5.0

`facts.json` records decisions that upstream DSPy 3.5.0 SIMBA makes. `TestOfflineSIMBADSPy350Differential` in `simba_dspy350_test.go` gets the same decision from Go's SIMBA and compares the two. Neither side calls a model.

The facts cover decisions, not random streams. Python's draws are never replayed in Go. A probability is compared as a distribution, and a sampled choice is compared as a property that holds across seeds. `mean_demos_removed_below_cap` is DSPy's mean over 400 observations, so Go's mean over 100,000 must lie within four of that sample's standard errors (0.116); `TestSIMBADemoRemovalMatchesDSPyDistribution` checks Go's mean against the exact expectation, 0.4386, within 0.01.

Go matches DSPy on all 20 recorded decisions. Any mismatch outside the stated tolerances fails the test. The generator also checks six program-run counts against DSPy for the Go rollout test. These checks do not establish identical prompts, model outputs, or accuracy.

## Regenerate

```bash
cd pkg/optimizers/testdata/simba_dspy350
uv run generate.py   # pins dspy==3.5.0 and numpy==2.5.5; writes facts.json
```

`generate.py` runs upstream code three ways. It rebuilds the nested helpers of `SIMBA.compile` from their code objects, calls the `simba_utils` strategies directly, and compiles a synthetic student whose scores depend only on the example and the `rollout_id`. Hooks read distributions, inputs, and counts. Output is byte-identical across runs.

## Facts

| Area | Facts | Behavior both share |
|---|---|---|
| parent sampling | `parent_pool_top_k_plus_baseline`, `parent_sampling_probabilities`, `parent_temperature_by_step`, `baseline_search_score` | Parents are the k best mean minibatch scores with the baseline in the last slot, sampled by softmax at a constant temperature; the baseline is never scored and samples at 0 |
| evidence and buckets | `bucket_order`, `program_runs_one_step` | Each example runs `num_candidates` times; buckets sort by max-to-min gap, then max, then max-to-average gap; one step of 3 candidates on 6 examples makes 54 runs |
| candidate registration | `programs_registered_one_step` | Every proposal joins the pool, including those whose strategy declined |
| percentile gates | `demo_gate_below_absolute_threshold`, `demo_gate_at_batch_10th_percentile`, `rule_gate_contrast`, `rule_gate_equal_scores`, `rule_gate_bad_at_batch_90th_percentile` | A demo needs a best run above the batch's 10th percentile; feedback also needs a worst run below its 90th, and equal runs get one-sided feedback |
| demo removal | `demos_dropped_at_cap`, `mean_demos_removed_below_cap`, `demos_dropped_when_max_demos_zero` | Each proposal drops `max(Poisson(n/max_demos), [n >= max_demos])` positions, drawn with replacement and shared by all predictors, with 3 in place of a `max_demos` of 0 |
| predictor-local generation | `demo_per_predictor_from_last_call`, `rule_predictors_rewritten` | A demo is each predictor's last call in the best run; feedback is appended to every predictor it names |
| minibatch selection | `two_minibatches_cover_trainset` | Minibatches walk a shuffled epoch |
| terminal selection | `minibatch_winner_is_argmax`, `validated_winner_steps` | The first best proposal wins the step; the baseline and evenly spaced winners, rounded half to even, are validated after the last step |

## Deliberate deviations

The fixtures above use successful runs. Separate tests in `simba_test.go` exercise these differences.

| Deviation | DSPy 3.5.0 | Go | Test |
|---|---|---|---|
| Stable softmax | `exp(s/T)` overflows; a 0-1000 metric raises `ValueError` | Subtracts the maximum first; probabilities are equal wherever DSPy's are finite | `TestSIMBASoftmaxIsStableForLargeMetrics` |
| Score domain | Allows negative rewards | A negative or nonfinite score returned without an error stops compilation, even alongside valid scores | `TestSIMBARejectsMixedInvalidScores` |
| Failed runs never teach | A crashed run scores 0, can rank best in its bucket, and keeps its partial trace | Failed runs supply no demo or feedback. An entirely unusable rollout step returns an error. | `TestSIMBAFailedRunsNeverTeach`, `TestSIMBAFailedScores` |
| Deployment scoring | Exceptions score 0 | Failures count as zero in the full mean. A program needs at least one valid score, even if that score is zero. Without an eligible proposal the step has no winner. Without an eligible finalist compilation fails. | `TestSIMBAFailedScores`, `TestSIMBANoUsableDeployment`, `TestSIMBASkipsBrokenFinalists` |
| Percentiles of usable runs | p10 and p90 include crashed runs at 0 | p10 and p90 cover usable runs only, with numpy's linear interpolation | `TestSIMBAFailedRunsNeverTeach`, `TestSIMBAPercentileMatchesNumpy` |
| Interruption | An exception ends the compile with nothing returned | Returns the original program until a full-dataset evaluation completes, then the first best fully evaluated program, with the error | `TestSIMBACancellationReturnsOnlyFullyEvaluatedPrograms`, `TestSIMBASearchErrorsReturnTheOriginalProgram` |

Go caps batch size at the trainset size where DSPy asserts. A parent sampling temperature of zero selects the best parent. Go fixes the demo input limit at DSPy's default of 100,000 characters.

DSPy assigns one model to a rollout and can use `teacher_settings` for the first rollout. Go keeps each predictor's model. `Predict` applies temperature 1 and the rollout ID over module defaults, then applies explicit per-call options. For example, `Refine` supplies its own temperature but keeps the rollout ID. Direct model calls outside `Predict`, including those in agents and the RLM REPL, do not receive these overrides.

For advice, Go uses the configured teacher or falls back to the default LLM. Without either, search warns when demos are enabled and fails when demos are disabled. Its JSON prompt omits DSPy's `program_code`, `better_reward_info`, and `worse_reward_info` fields.

## Accepted upstream behavior

- The baseline samples at 0 until terminal validation.
- Rollout IDs repeat every step. With caching on, a later step replays the same samples for the same prompt.
- `max_demos` is not a cap. A student with more demos keeps most of them.
- A batch whose runs all score the same adds no demo and asks for no feedback.

## Not covered

Rule-prompt content is not compared; Go asks for the same `module_advice` dictionary in JSON. `TestSIMBARunsTrialsAtRolloutSettingsAndDeploysUnchanged` checks rollout sampling against model-call counts from real DSPy 3.5.0 compiles, and `TestSIMBARolloutsAreSeparateCacheEntries` checks rollouts through the cache.
