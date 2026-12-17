package optimizers

import (
	"context"
	"encoding/json"
	"maps"
	"math"
	"math/rand"
	"os"
	"reflect"
	"slices"
	"strings"
	"sync"
	"testing"

	"github.com/XiaoConstantine/dspy-go/pkg/core"
	"github.com/XiaoConstantine/dspy-go/pkg/internal/rollout"
	"github.com/XiaoConstantine/dspy-go/pkg/modules"
	"github.com/stretchr/testify/require"
)

// simbaSampledTolerance is the tolerance of facts whose DSPy value is a sample
// mean, as each fact's description says: four standard errors of that sample.
var simbaSampledTolerance = map[string]float64{
	// 400 observations of a count with standard deviation 0.58.
	"mean_demos_removed_below_cap": 4 * 0.58 / 20,
}

// TestOfflineSIMBADSPy350Differential runs each fact recorded from upstream
// DSPy 3.5.0 (testdata/simba_dspy350) against Go. It checks decisions, not
// random streams: Go's draws never need to match Python's.
func TestOfflineSIMBADSPy350Differential(t *testing.T) {
	raw, err := os.ReadFile("testdata/simba_dspy350/facts.json")
	require.NoError(t, err)
	var fixture struct {
		DSPyVersion string `json:"dspy_version"`
		Facts       []struct {
			ID     string         `json:"id"`
			Inputs map[string]any `json:"inputs"`
			Python any            `json:"python"`
		} `json:"facts"`
	}
	require.NoError(t, json.Unmarshal(raw, &fixture))
	require.Equal(t, "3.5.0", fixture.DSPyVersion)

	seen := map[string]bool{}
	for _, fact := range fixture.Facts {
		seen[fact.ID] = true
		t.Run(fact.ID, func(t *testing.T) {
			goFact, ok := simbaDSPyFacts[fact.ID]
			require.True(t, ok, "no Go side for this fact")
			got := jsonValue(t, goFact(t, fact.Inputs))
			tolerance, _ := fact.Inputs["tolerance"].(float64)
			tolerance = max(tolerance, simbaSampledTolerance[fact.ID])
			same := approxEqual(fact.Python, got, max(tolerance, 1e-9))
			require.True(t, same, "DSPy 3.5.0: %v, Go: %v", fact.Python, got)
		})
	}
	for id := range simbaDSPyFacts {
		require.True(t, seen[id], "%s has no recorded DSPy fact", id)
	}
	for id := range simbaSampledTolerance {
		require.True(t, seen[id], "%s is not a recorded DSPy fact", id)
	}
}

func jsonValue(t *testing.T, value any) any {
	data, err := json.Marshal(value)
	require.NoError(t, err)
	var out any
	require.NoError(t, json.Unmarshal(data, &out))
	return out
}

func approxEqual(a, b any, tolerance float64) bool {
	switch a := a.(type) {
	case float64:
		b, ok := b.(float64)
		return ok && math.Abs(a-b) <= tolerance
	case []any:
		b, ok := b.([]any)
		if !ok || len(a) != len(b) {
			return false
		}
		for i := range a {
			if !approxEqual(a[i], b[i], tolerance) {
				return false
			}
		}
		return true
	case map[string]any:
		b, ok := b.(map[string]any)
		if !ok || len(a) != len(b) {
			return false
		}
		for k, v := range a {
			if !approxEqual(v, b[k], tolerance) {
				return false
			}
		}
		return true
	}
	return reflect.DeepEqual(a, b)
}

func floats(value any) []float64 {
	var out []float64
	for _, v := range value.([]any) {
		out = append(out, v.(float64))
	}
	return out
}

func simbaFactTable(in map[string]any) [][]float64 {
	var table [][]float64
	for _, row := range in["table"].([]any) {
		table = append(table, floats(row))
	}
	return table
}

// simbaFactPredictors returns predictors first, second, and third, each
// holding demos demonstrations.
func simbaFactPredictors(demos int) core.Program {
	mods := map[string]core.Module{}
	for _, name := range []string{"first", "second", "third"} {
		p := modules.NewPredict(core.NewSignature([]core.InputField{{Name: "q"}}, []core.OutputField{{Name: "a"}}).WithInstruction("BASE"))
		for i := range demos {
			p.Demos = append(p.Demos, core.Example{Inputs: map[string]any{"q": i}, Outputs: map[string]any{"a": "x"}})
		}
		mods[name] = p
	}
	return core.NewProgram(mods, nil)
}

// simbaFactDemosRemoved reports how many demos a proposal from predictors
// holding demos each lost from "first".
func simbaFactDemosRemoved(s *SIMBA, maxDemos, demos int) int {
	s.config.MaxDemos = maxDemos
	candidate := simbaFactPredictors(demos)
	s.dropDemos(candidate)
	return demos - len(candidate.Modules["first"].(*modules.Predict).Demos)
}

func simbaFactRemovals(maxDemos, demos int) []int {
	s := NewSIMBA()
	s.rng = rand.New(rand.NewSource(1))
	removed := make([]int, 100000)
	for i := range removed {
		removed[i] = simbaFactDemosRemoved(s, maxDemos, demos)
	}
	return removed
}

func simbaFactRun(score float64, trace ...simbaCall) simbaRun {
	return simbaRun{example: core.Example{Inputs: map[string]any{"q": "x"}, Outputs: map[string]any{"a": "y"}},
		prediction: map[string]any{"a": score}, score: score, trace: trace}
}

// simbaFactDemo reports whether a demo strategy applies to a bucket of the
// good and bad runs.
func simbaFactDemo(t *testing.T, in map[string]any) bool {
	good, bad := gate(in)
	bucket := simbaBucket{runs: []simbaRun{
		simbaFactRun(good, simbaCall{name: "first", inputs: map[string]any{"q": "x"}, outputs: map[string]any{"a": "y"}}),
		simbaFactRun(bad),
	}}
	applied, err := NewSIMBA().appendDemo(t.Context(), simbaFactPredictors(0), bucket, in["p10"].(float64), in["p90"].(float64))
	require.NoError(t, err)
	return applied
}

// simbaFactRule asks Go for feedback from one bucket and reports whether it
// asked the prompt model, and how many predictors' instructions changed.
func simbaFactRule(t *testing.T, in map[string]any) (bool, int) {
	good, bad := gate(in)
	p10, p90 := 0.0, 1.0
	if _, ok := in["p10"]; ok {
		p10, p90 = in["p10"].(float64), in["p90"].(float64)
	}
	s := newSIMBAScript(simbaAdvice(map[string]string{"first": "ADVICE", "second": "ADVICE"}))
	trace := []simbaCall{{name: "first", inputs: map[string]any{"q": "x"}, outputs: map[string]any{"a": "y"}},
		{name: "second", inputs: map[string]any{"q": "y"}, outputs: map[string]any{"a": "z"}}}
	program := simbaFactPredictors(0)
	applied, err := s.appendRule(t.Context(), program, simbaBucket{runs: []simbaRun{simbaFactRun(good, trace...), simbaFactRun(bad, trace...)}}, p10, p90)
	require.NoError(t, err)
	changed := 0
	for _, module := range program.Modules {
		if strings.HasSuffix(module.GetSignature().Instruction, "\n\nADVICE") {
			changed++
		}
	}
	return applied && len(s.promptModel.(*simbaScriptModel).prompts) > 0, changed
}

// simbaFactCompile compiles a one-predictor program whose rollouts score
// table[id][rollout] and whose other runs score by instruction. It counts
// program runs.
func simbaFactCompile(t *testing.T, seed int64, table [][]float64, examples int, opts ...SIMBAOption) (*SIMBA, int) {
	var mu sync.Mutex
	runs := 0
	program := simbaContextProgram(func(ctx context.Context, instruction string, id int) float64 {
		mu.Lock()
		runs++
		mu.Unlock()
		if r, ok := rollout.ID(ctx); ok {
			if id < len(table) {
				return table[id][r%len(table[id])]
			}
			return 0.5
		}
		return float64(len(instruction)%5) / 4 // Distinct, deterministic proposal scores.
	})
	calls := 0
	s := newSIMBAScript(func(string) string {
		calls++
		reply, _ := json.Marshal(map[string]any{"module_advice": map[string]string{"predict": strings.Repeat("A", calls)}})
		return string(reply)
	}, append([]SIMBAOption{WithLLMConcurrency(1)}, opts...)...)
	s.rng = rand.New(rand.NewSource(seed))
	_, err := s.CompileExamples(t.Context(), program, simbaExamples(examples), simbaTableMetric)
	require.NoError(t, err)
	return s, runs
}

var simbaFactUniform = [][]float64{{0.5}}

func gate(in map[string]any) (good, bad float64) {
	return in["good"].(float64), in["bad"].(float64)
}

func count(in map[string]any, key string) int { return int(in[key].(float64)) }

// Every parent draw is 0.75, so both strategies switch at gap = T * log(3).
type simbaFixedDraw struct{}

func (simbaFixedDraw) Seed(int64)   {}
func (simbaFixedDraw) Int63() int64 { return 3 << 61 }

var simbaDSPyFacts = map[string]func(*testing.T, map[string]any) any{
	"parent_pool_top_k_plus_baseline": func(_ *testing.T, in map[string]any) any {
		search := &simbaSearch{}
		for _, scores := range in["scores"].([]any) {
			search.programs = append(search.programs, core.Program{})
			values := floats(scores)
			var mean float64
			for _, value := range values {
				mean += value / float64(len(values))
			}
			search.scores = append(search.scores, mean)
		}
		return search.topPrograms(count(in, "k"))
	},
	"parent_sampling_probabilities": func(_ *testing.T, in map[string]any) any {
		rng := rand.New(rand.NewSource(1))
		probs := simbaSoftmax(floats(in["scores"]), in["temperature"].(float64))
		freq := make([]float64, len(probs))
		const draws = 200000
		for range draws {
			freq[simbaChoose(rng, probs)] += 1.0 / draws
		}
		return freq
	},
	"parent_temperature_by_step": func(t *testing.T, in map[string]any) any {
		// Keep the completed steps, but give each step its own two-parent
		// score gap so we can locate its sampling threshold independently.
		lo := make([]float64, count(in, "steps"))
		hi := make([]float64, len(lo))
		for i := range hi {
			hi[i] = 1
		}
		base := simbaScoreProgram(func(string, int) float64 { return 0 })
		for range 34 {
			s := newSIMBAScript(simbaAdvice(nil), WithSIMBANumCandidates(2), WithSamplingTemperature(in["temperature"].(float64)))
			s.rng = rand.New(simbaFixedDraw{})
			for step := range hi {
				gap := (lo[step] + hi[step]) / 2
				better := simbaScoreProgram(func(string, int) float64 { return gap })
				s.search = &simbaSearch{programs: []core.Program{base, better}, scores: []float64{0, gap}, order: []int{0}}
				require.NoError(t, s.runStep(t.Context(), step, simbaExamples(1), core.MetricScorer(simbaTableMetric)))
				result := s.state.PerformanceLog[step]
				require.Equal(t, []float64{result.RolloutScore}, result.CandidateScores, "proposal and rollout parents differ at step %d", step)
				if result.RolloutScore == gap {
					hi[step] = gap
				} else {
					lo[step] = gap
				}
			}
		}
		for i := range hi {
			hi[i] /= math.Log(3)
		}
		return hi
	},
	"baseline_search_score": func(t *testing.T, in map[string]any) any {
		table := simbaFactTable(in)
		s, _ := simbaFactCompile(t, 0, table, len(table), WithSIMBAMaxSteps(3), WithSIMBANumCandidates(3), WithSIMBABatchSize(len(table)))
		return s.search.scores[0]
	},
	"bucket_order": func(t *testing.T, in map[string]any) any {
		table := simbaFactTable(in)
		s := NewSIMBA(WithSIMBANumCandidates(3))
		program := simbaContextProgram(func(ctx context.Context, _ string, id int) float64 {
			r, _ := rollout.ID(ctx)
			return table[id][r]
		})
		batch := simbaExamples(len(table))
		runs, err := s.rollouts(t.Context(), program.Clone, batch, core.MetricScorer(simbaTableMetric))
		require.NoError(t, err)
		var ids []int
		for _, bucket := range simbaBuckets(runs, len(batch)) {
			ids = append(ids, bucket.runs[0].example.Inputs["id"].(int))
		}
		return ids
	},
	"programs_registered_one_step": func(t *testing.T, in map[string]any) any {
		s, _ := simbaFactCompile(t, 0, simbaFactUniform, count(in, "batch_size"), WithSIMBAMaxSteps(1),
			WithSIMBANumCandidates(count(in, "num_candidates")), WithSIMBABatchSize(count(in, "batch_size")))
		return len(s.search.programs) - 1
	},
	"program_runs_one_step": func(t *testing.T, in map[string]any) any {
		_, runs := simbaFactCompile(t, 0, simbaFactUniform, count(in, "trainset"), WithSIMBAMaxSteps(1),
			WithSIMBANumCandidates(count(in, "num_candidates")), WithSIMBABatchSize(count(in, "batch_size")))
		return runs
	},
	"demo_gate_below_absolute_threshold": func(t *testing.T, in map[string]any) any { return simbaFactDemo(t, in) },
	"demo_gate_at_batch_10th_percentile": func(t *testing.T, in map[string]any) any { return simbaFactDemo(t, in) },
	"rule_gate_contrast": func(t *testing.T, in map[string]any) any {
		asked, _ := simbaFactRule(t, in)
		return asked
	},
	"rule_gate_equal_scores": func(t *testing.T, in map[string]any) any {
		asked, _ := simbaFactRule(t, in)
		return asked
	},
	"rule_gate_bad_at_batch_90th_percentile": func(t *testing.T, in map[string]any) any {
		asked, _ := simbaFactRule(t, in)
		return asked
	},
	"demos_dropped_at_cap": func(_ *testing.T, in map[string]any) any {
		return slices.Min(simbaFactRemovals(count(in, "max_demos"), count(in, "demos"))) >= 1
	},
	"mean_demos_removed_below_cap": func(_ *testing.T, in map[string]any) any {
		removed := simbaFactRemovals(count(in, "max_demos"), count(in, "demos"))
		var total float64
		for _, n := range removed {
			total += float64(n) / float64(len(removed))
		}
		return total
	},
	"demos_dropped_when_max_demos_zero": func(_ *testing.T, in map[string]any) any {
		return slices.Min(simbaFactRemovals(count(in, "max_demos"), count(in, "demos"))) >= 1
	},
	"demo_per_predictor_from_last_call": func(t *testing.T, in map[string]any) any {
		var trace []simbaCall
		for _, call := range in["trace"].([]any) {
			call := call.([]any)
			trace = append(trace, simbaCall{name: call[0].(string), inputs: map[string]any{"q": call[1]}, outputs: map[string]any{"a": call[2]}})
		}
		program := simbaFactPredictors(0)
		applied, err := NewSIMBA().appendDemo(t.Context(), program, simbaBucket{runs: []simbaRun{simbaFactRun(1, trace...)}}, 0, 1)
		require.NoError(t, err)
		require.True(t, applied)
		demos := map[string][]map[string]any{}
		for name, module := range program.Modules {
			demos[name] = []map[string]any{}
			for _, demo := range module.(*modules.Predict).GetDemos() {
				merged := maps.Clone(demo.Inputs)
				maps.Copy(merged, demo.Outputs)
				demos[name] = append(demos[name], merged)
			}
		}
		return demos
	},
	"rule_predictors_rewritten": func(t *testing.T, in map[string]any) any {
		_, changed := simbaFactRule(t, in)
		return changed
	},
	"two_minibatches_cover_trainset": func(_ *testing.T, in map[string]any) any {
		examples := simbaExamples(count(in, "trainset"))
		for seed := range int64(200) {
			rng := rand.New(rand.NewSource(seed))
			search := &simbaSearch{order: rng.Perm(len(examples))}
			seen := map[int]bool{}
			for range 2 {
				for _, example := range search.nextBatch(rng, examples, count(in, "batch_size")) {
					seen[example.Inputs["id"].(int)] = true
				}
			}
			if len(seen) != len(examples) {
				return false
			}
		}
		return true
	},
	"minibatch_winner_is_argmax": func(t *testing.T, in map[string]any) any {
		for seed := range int64(3) {
			s, _ := simbaFactCompile(t, seed, [][]float64{{1, 0, 0}, {1, 1, 0}, {0.5, 0, 1}}, 6,
				WithSIMBAMaxSteps(count(in, "steps")), WithSIMBANumCandidates(3), WithSIMBABatchSize(3))
			first := 1
			for step, result := range s.GetState().PerformanceLog {
				best := 0
				for i := range result.CandidateScores {
					instruction := s.search.programs[first+i].Modules["predict"].GetSignature().Instruction
					score := float64(len(instruction)%5) / 4
					require.Equal(t, score, result.CandidateScores[i])
					if score > result.CandidateScores[best] {
						best = i
					}
				}
				if s.search.winners[step+1].pool != first+best {
					return false
				}
				first += len(result.CandidateScores)
			}
		}
		return true
	},
	"validated_winner_steps": func(t *testing.T, in map[string]any) any {
		s, _ := simbaFactCompile(t, 0, simbaFactUniform, count(in, "trainset"), WithSIMBAMaxSteps(count(in, "steps")),
			WithSIMBANumCandidates(count(in, "num_candidates")), WithSIMBABatchSize(count(in, "batch_size")))
		var validated []any
		for _, index := range s.search.validated {
			if step := s.search.winners[index].step; step < 0 {
				validated = append(validated, "baseline")
			} else {
				validated = append(validated, step)
			}
		}
		return validated
	},
}
