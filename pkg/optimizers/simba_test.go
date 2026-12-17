package optimizers

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"math/rand"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/XiaoConstantine/dspy-go/pkg/cache"
	"github.com/XiaoConstantine/dspy-go/pkg/core"
	dspyerrors "github.com/XiaoConstantine/dspy-go/pkg/errors"
	"github.com/XiaoConstantine/dspy-go/pkg/internal/rollout"
	"github.com/XiaoConstantine/dspy-go/pkg/logging"
	"github.com/XiaoConstantine/dspy-go/pkg/modules"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// simbaScriptModel serializes a scripted prompt model without serializing the
// optimizer, and records the prompts it receives.
type simbaScriptModel struct {
	*offlineLLM
	mu      sync.Mutex
	respond func(string) string
	prompts []string
}

func (m *simbaScriptModel) Generate(ctx context.Context, prompt string, _ ...core.GenerateOption) (*core.LLMResponse, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	m.prompts = append(m.prompts, prompt)
	return &core.LLMResponse{Content: m.respond(prompt)}, nil
}

func newSIMBAScript(respond func(string) string, opts ...SIMBAOption) *SIMBA {
	s := NewSIMBA(opts...)
	s.rng = rand.New(rand.NewSource(1))
	s.promptModel = &simbaScriptModel{offlineLLM: newOfflineLLM(), respond: respond}
	return s
}

// simbaAdvice replies to feedback prompts with advice for the given predictors.
func simbaAdvice(advice map[string]string) func(string) string {
	reply, _ := json.Marshal(map[string]any{"discussion": "compared", "module_advice": advice})
	return func(string) string { return string(reply) }
}

// simbaContextProgram runs one predictor, "predict", whose instruction and the
// call's context decide the score; it never calls a model.
func simbaContextProgram(score func(ctx context.Context, instruction string, id int) float64) core.Program {
	sig := core.NewSignature([]core.InputField{{Name: "id"}}, []core.OutputField{{Name: "answer"}}).WithInstruction("BASE")
	return core.NewProgramWithForwardFactory(map[string]core.Module{"predict": modules.NewPredict(sig)},
		func(ms map[string]core.Module) func(context.Context, map[string]any) (map[string]any, error) {
			return func(ctx context.Context, inputs map[string]any) (map[string]any, error) {
				instruction := ms["predict"].GetSignature().Instruction
				return map[string]any{"answer": instruction, "score": score(ctx, instruction, inputs["id"].(int))}, nil
			}
		})
}

func simbaScoreProgram(score func(string, int) float64) core.Program {
	return simbaContextProgram(func(_ context.Context, instruction string, id int) float64 { return score(instruction, id) })
}

func simbaExamples(n int) []core.Example {
	examples := make([]core.Example, n)
	for i := range examples {
		examples[i] = core.Example{Inputs: map[string]any{"id": i}, Outputs: map[string]any{"answer": "target"}}
	}
	return examples
}

func simbaTableMetric(_, prediction map[string]any) float64 { return prediction["score"].(float64) }

// simbaOptionsLLM records the options of every call and answers with the
// rollout ID it was given, or "deploy" without one.
type simbaOptionsLLM struct {
	core.LLM
	id    string
	mu    sync.Mutex
	calls []core.GenerateOptions
}

func (m *simbaOptionsLLM) ModelID() string      { return m.id }
func (m *simbaOptionsLLM) ProviderName() string { return "test" }
func (m *simbaOptionsLLM) Capabilities() []core.Capability {
	return []core.Capability{core.CapabilityCompletion}
}

func (m *simbaOptionsLLM) Generate(ctx context.Context, prompt string, opts ...core.GenerateOption) (*core.LLMResponse, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	var o core.GenerateOptions
	for _, opt := range opts {
		opt(&o)
	}
	m.mu.Lock()
	m.calls = append(m.calls, o)
	m.mu.Unlock()
	answer := "deploy"
	if o.RolloutID != nil {
		answer = fmt.Sprintf("r%d", *o.RolloutID)
	}
	return &core.LLMResponse{Content: "answer: " + answer}, nil
}

func simbaOptionsProgram(t *testing.T, model core.LLM) core.Program {
	t.Helper()
	p := modules.NewPredict(core.NewSignature([]core.InputField{{Name: "id"}}, []core.OutputField{{Name: "answer", Prefix: "answer:"}}).WithInstruction("BASE")).
		WithTextOutput().WithDefaultOptions(core.WithGenerateOptions(core.WithMaxTokens(133), core.WithTemperature(0.31)))
	p.SetLLM(model)
	return core.NewProgramFromModule("qa", p)
}

func TestSIMBADefaultsMatchDSPy(t *testing.T) {
	config := NewSIMBA().GetConfig()
	assert.Equal(t, SIMBAConfig{BatchSize: 32, MaxSteps: 8, NumCandidates: 6, SamplingTemperature: 0.2, MaxDemos: 4}, config)
}

func TestSIMBARejectsInvalidSettings(t *testing.T) {
	for name, opt := range map[string]SIMBAOption{
		"no candidates": WithSIMBANumCandidates(0), "negative candidates": WithSIMBANumCandidates(-1), "empty batch": WithSIMBABatchSize(0),
	} {
		t.Run(name, func(t *testing.T) {
			_, err := newSIMBAScript(simbaAdvice(nil), opt).CompileExamples(t.Context(),
				simbaScoreProgram(func(string, int) float64 { return 1 }), simbaExamples(1), simbaTableMetric)
			require.Error(t, err)
		})
	}
}

func TestSIMBARolloutPreservesRefineTemperatures(t *testing.T) {
	model := &simbaOptionsLLM{id: t.Name()}
	program := simbaOptionsProgram(t, model)
	refine := modules.NewRefine(program.Modules["qa"], modules.RefineConfig{
		N:        2,
		RewardFn: func(_, _ map[string]any) float64 { return 0 },
	})
	for _, ctx := range []context.Context{t.Context(), rollout.With(t.Context(), 3)} {
		_, err := refine.Process(ctx, map[string]any{"id": 0})
		require.NoError(t, err)
	}
	require.Len(t, model.calls, 4)
	require.NotEqual(t, model.calls[0].Temperature, model.calls[1].Temperature)
	for i := range 2 {
		assert.Equal(t, model.calls[i].Temperature, model.calls[i+2].Temperature)
		require.NotNil(t, model.calls[i+2].RolloutID)
		assert.Equal(t, 3, *model.calls[i+2].RolloutID)
	}
}

// Call counts come from real DSPy 3.5.0 compiles of the same shapes on a
// six-example trainset whose metric is always 1: rollouts, proposals scored on
// the minibatch, then the terminal validation.
func TestSIMBARunsTrialsAtRolloutSettingsAndDeploysUnchanged(t *testing.T) {
	for _, tc := range []struct{ batch, steps, k, calls int }{
		{1, 3, 3, 36}, {2, 1, 3, 22}, {6, 1, 3, 54}, {4, 5, 2, 118}, {3, 8, 3, 168}, {5, 7, 2, 193},
	} {
		t.Run(fmt.Sprintf("batch=%d/steps=%d/k=%d", tc.batch, tc.steps, tc.k), func(t *testing.T) {
			model := &simbaOptionsLLM{id: t.Name()}
			program := simbaOptionsProgram(t, model)
			s := newSIMBAScript(simbaAdvice(nil), WithSIMBABatchSize(tc.batch), WithSIMBAMaxSteps(tc.steps),
				WithSIMBANumCandidates(tc.k), WithLLMConcurrency(3))
			_, err := s.CompileExamples(t.Context(), program, simbaExamples(6), func(map[string]any, map[string]any) float64 { return 1 })
			require.NoError(t, err)
			require.Len(t, model.calls, tc.calls)
			rollouts := make([]int, tc.k)
			for _, o := range model.calls {
				assert.Equal(t, 133, o.MaxTokens, "a trial keeps the predictor's other defaults")
				if o.RolloutID == nil {
					assert.Equal(t, 0.31, o.Temperature, "scoring runs at deployment settings")
					continue
				}
				assert.Equal(t, 1.0, o.Temperature)
				rollouts[*o.RolloutID]++
			}
			for id, n := range rollouts {
				assert.Equal(t, tc.batch*tc.steps, n, "rollout %d runs once per example and step", id)
			}
			before := len(model.calls)
			_, err = program.Execute(t.Context(), map[string]any{"id": 0})
			require.NoError(t, err)
			assert.Nil(t, model.calls[before].RolloutID, "the input program never carries a trial")
		})
	}
}

// Each rollout reaches the model once per prompt through every cache layer,
// separately from deployment calls; repeating a rollout ID replays its entry.
func TestSIMBARolloutsAreSeparateCacheEntries(t *testing.T) {
	t.Setenv("DSPY_CACHE_ENABLED", "true")
	t.Setenv("DSPY_CACHE_TYPE", "memory")
	model := &simbaOptionsLLM{id: t.TempDir()}
	cached := cache.WrapWithCache(model, nil)
	require.IsType(t, &cache.CachedLLM{}, cached)
	program := simbaOptionsProgram(t, cached)
	// Every run scores 1, so every strategy declines and all programs share
	// one prompt.
	s := newSIMBAScript(simbaAdvice(nil), WithSIMBABatchSize(1), WithSIMBAMaxSteps(3), WithSIMBANumCandidates(2), WithLLMConcurrency(1))
	_, err := s.CompileExamples(t.Context(), program, simbaExamples(1), func(map[string]any, map[string]any) float64 { return 1 })
	require.NoError(t, err)
	var seen []string
	for _, o := range model.calls {
		if o.RolloutID == nil {
			seen = append(seen, "deploy")
		} else {
			seen = append(seen, fmt.Sprintf("r%d", *o.RolloutID))
		}
	}
	assert.ElementsMatch(t, []string{"r0", "r1", "deploy"}, seen)
}

func TestSIMBAPercentileMatchesNumpy(t *testing.T) {
	// numpy 2.5.5 numpy.percentile with its default linear method.
	for _, tc := range []struct {
		scores   []float64
		p10, p90 float64
	}{
		{[]float64{0, 0, 0.5, 1, 1}, 0, 1},
		{[]float64{0.1, 0.2, 0.4, 0.8, 1.6}, 0.14, 1.2800000000000002},
		{[]float64{3, 1, 2}, 1.2, 2.8},
		{[]float64{5}, 5, 5},
		{[]float64{0.25, 0.75}, 0.3, 0.7},
		{[]float64{0.3, 0.1}, 0.12000000000000001, 0.27999999999999997}, // b-(b-a)(1-t) above the midpoint, not a+(b-a)t.
	} {
		assert.Equal(t, tc.p10, simbaPercentile(tc.scores, 10), "%v", tc.scores)
		assert.Equal(t, tc.p90, simbaPercentile(tc.scores, 90), "%v", tc.scores)
	}
}

// simbaRolloutCoT runs a ChainOfThought predictor "first" twice and a Predict
// "last" once. Its model answers by rollout: rollout 1 is right, the others
// wrong, and deployment calls are wrong unless "last" holds advice.
func simbaRolloutCoT(t *testing.T, crash int) (core.Program, *[]string) {
	t.Helper()
	model := &simbaFuncLLM{respond: func(prompt string, o core.GenerateOptions) string {
		r := -1
		if o.RolloutID != nil {
			r = *o.RolloutID
		}
		if strings.Contains(prompt, "token:") && !strings.Contains(prompt, "rationale") {
			if r == 1 || strings.Contains(prompt, "ADVICE-last") {
				return "answer: target"
			}
			return "answer: wrong"
		}
		return fmt.Sprintf("rationale: from r%d\ntoken: middle-r%d", r, r)
	}}
	first := modules.NewChainOfThought(core.NewSignature([]core.InputField{{Name: "question"}},
		[]core.OutputField{{Name: "token", Prefix: "token:"}}).WithInstruction("FIRST"))
	first.Predict.WithTextOutput()
	last := modules.NewPredict(core.NewSignature([]core.InputField{{Name: "token"}},
		[]core.OutputField{{Name: "answer", Prefix: "answer:"}}).WithInstruction("LAST")).WithTextOutput()
	first.SetLLM(model)
	last.SetLLM(model)
	var mu sync.Mutex
	var crashed []string
	program := core.NewProgramWithForwardFactory(map[string]core.Module{"first": first, "last": last},
		func(ms map[string]core.Module) func(context.Context, map[string]any) (map[string]any, error) {
			return func(ctx context.Context, inputs map[string]any) (map[string]any, error) {
				if _, err := ms["first"].Process(ctx, map[string]any{"question": "discard"}); err != nil {
					return nil, err
				}
				middle, err := ms["first"].Process(ctx, map[string]any{"question": fmt.Sprintf("q%d", inputs["id"])})
				if err != nil {
					return nil, err
				}
				answer, err := ms["last"].Process(ctx, map[string]any{"token": middle["token"]})
				if err != nil {
					return nil, err
				}
				if r, ok := rollout.ID(ctx); ok && r == crash {
					mu.Lock()
					crashed = append(crashed, fmt.Sprint(middle["token"]))
					mu.Unlock()
					return nil, errors.New("crashed after its predictors ran")
				}
				return answer, nil
			}
		})
	return program, &crashed
}

type simbaFuncLLM struct {
	core.LLM
	respond func(string, core.GenerateOptions) string
}

func (m *simbaFuncLLM) ModelID() string      { return "func" }
func (m *simbaFuncLLM) ProviderName() string { return "test" }
func (m *simbaFuncLLM) Capabilities() []core.Capability {
	return []core.Capability{core.CapabilityCompletion}
}

func (m *simbaFuncLLM) Generate(ctx context.Context, prompt string, opts ...core.GenerateOption) (*core.LLMResponse, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	var o core.GenerateOptions
	for _, opt := range opts {
		opt(&o)
	}
	return &core.LLMResponse{Content: m.respond(prompt, o)}, nil
}

func simbaAnswerMetric(_, prediction map[string]any) float64 {
	if prediction["answer"] == "target" {
		return 1
	}
	return 0
}

// Proposals for a program of nested predictors either give every predictor
// its last call in the best rollout as a demo, or append one feedback reply
// to every predictor it names.
func TestSIMBAProposalsCoverNestedPredictors(t *testing.T) {
	program, _ := simbaRolloutCoT(t, -1)
	s := newSIMBAScript(simbaAdvice(map[string]string{"first": "ADVICE-first", "last": "ADVICE-last"}),
		WithSIMBABatchSize(3), WithSIMBAMaxSteps(1), WithSIMBANumCandidates(2), WithLLMConcurrency(2))
	optimized, err := s.CompileExamples(t.Context(), program, simbaExamples(3), simbaAnswerMetric)
	require.NoError(t, err)
	require.Len(t, s.search.programs, 4, "baseline plus num_candidates+1 proposals")
	kinds := map[string]int{}
	for _, proposal := range s.search.programs[1:] {
		first := proposal.Modules["first"].(*modules.ChainOfThought).Predict
		last := proposal.Modules["last"].(*modules.Predict)
		switch {
		case len(first.Demos) == 1:
			kinds["demo"]++
			require.Len(t, last.Demos, 1)
			assert.Equal(t, "FIRST", first.GetSignature().Instruction)
			assert.NotEqual(t, "discard", first.Demos[0].Inputs["question"], "a predictor keeps its last call")
			assert.Equal(t, map[string]any{"rationale": "from r1", "token": "middle-r1"}, first.Demos[0].Outputs)
			assert.Equal(t, map[string]any{"token": "middle-r1"}, last.Demos[0].Inputs)
			assert.Equal(t, map[string]any{"answer": "target"}, last.Demos[0].Outputs)
		default:
			kinds["rule"]++
			assert.Empty(t, first.Demos)
			assert.Equal(t, "FIRST\n\nADVICE-first", first.GetSignature().Instruction)
			assert.Equal(t, "LAST\n\nADVICE-last", last.GetSignature().Instruction)
		}
	}
	assert.Positive(t, kinds["demo"])
	assert.Positive(t, kinds["rule"])
	assert.Equal(t, 1.0, s.GetState().BestScore)
	got, err := optimized.Execute(t.Context(), map[string]any{"id": 9})
	require.NoError(t, err)
	assert.Equal(t, "target", got["answer"])
	assert.Equal(t, "FIRST", program.Modules["first"].GetSignature().Instruction, "the input program is unchanged")
}

// A crashed run never supplies a demo or feedback, and its score is not part
// of the batch percentiles. DSPy would score it 0, below every real run.
func TestSIMBAFailedRunsNeverTeach(t *testing.T) {
	program, crashed := simbaRolloutCoT(t, 2)
	s := newSIMBAScript(simbaAdvice(map[string]string{"last": "ADVICE-last"}),
		WithSIMBABatchSize(1), WithSIMBAMaxSteps(1), WithSIMBANumCandidates(3), WithSIMBAMaxDemos(0))
	_, err := s.CompileExamples(t.Context(), program, simbaExamples(1), simbaAnswerMetric)
	require.NoError(t, err)
	require.NotEmpty(t, *crashed)
	prompts := s.promptModel.(*simbaScriptModel).prompts
	require.NotEmpty(t, prompts, "rollouts 0 and 1 still contrast")
	for _, prompt := range prompts {
		assert.NotContains(t, prompt, "middle-r2")
		assert.Contains(t, prompt, "worse_reward_value:\n0\n")
		assert.Contains(t, prompt, "better_reward_value:\n1\n")
	}
	for _, run := range []simbaRun{{err: errors.New("x"), score: 9}, {score: math.NaN()}, {score: math.Inf(1)}} {
		assert.False(t, run.usable())
	}
	buckets := simbaBuckets([]simbaRun{{score: 0.2}, {score: 5, err: errors.New("crash")}, {score: 0.4}}, 1)
	require.Len(t, buckets, 1)
	assert.Len(t, buckets[0].runs, 2)
	assert.Equal(t, 0.4, buckets[0].maxScore)
	assert.Empty(t, simbaBuckets([]simbaRun{{err: errors.New("crash")}}, 1), "an example without usable runs has no bucket")
}

func TestSIMBASoftmaxIsStableForLargeMetrics(t *testing.T) {
	assert.Equal(t, []float64{1, 0}, simbaSoftmax([]float64{1000, 0}, 0.2))
	probs := simbaSoftmax([]float64{1000, 999.9, 0}, 0.2)
	assert.InDelta(t, 1/(1+math.Exp(-0.5)), probs[0], 1e-12)
	assert.Equal(t, []float64{1, 0, 0}, simbaSoftmax([]float64{0.5, 0.5, 0.1}, 0), "zero temperature takes the first best")

	// A 0-1000 metric crashes DSPy 3.5.0's softmax; here the search completes.
	program := simbaContextProgram(func(ctx context.Context, instruction string, id int) float64 {
		if r, ok := rollout.ID(ctx); ok {
			return float64(1000 * (r % 2))
		}
		if strings.Contains(instruction, "ADVICE") {
			return 1000
		}
		return 0
	})
	s := newSIMBAScript(simbaAdvice(map[string]string{"predict": "ADVICE"}), WithSIMBABatchSize(2),
		WithSIMBAMaxSteps(3), WithSIMBANumCandidates(2), WithSIMBAMaxDemos(0))
	_, err := s.CompileExamples(t.Context(), program, simbaExamples(4), simbaTableMetric)
	require.NoError(t, err)
	assert.Equal(t, 1000.0, s.GetState().BestScore)
}

func TestSIMBATiesGoToTheEarlierProgram(t *testing.T) {
	search := &simbaSearch{programs: make([]core.Program, 5), scores: []float64{0, 0.5, 0.7, 0.5, 0.7}}
	assert.Equal(t, []int{2, 4, 0}, search.topPrograms(3), "equal means keep pool order")
	assert.Equal(t, []int{2, 4, 1, 3, 0}, search.topPrograms(9))

	buckets := simbaBuckets([]simbaRun{
		{example: simbaExamples(2)[0], score: 1}, {example: simbaExamples(2)[1], score: 1},
		{example: simbaExamples(2)[0], score: 0}, {example: simbaExamples(2)[1], score: 0},
	}, 2)
	assert.Equal(t, 0, buckets[0].runs[0].example.Inputs["id"], "equal buckets keep batch order")

	// Every proposal ties on the minibatch: the first wins.
	calls := 0
	s := newSIMBAScript(func(string) string {
		calls++
		reply, _ := json.Marshal(map[string]any{"module_advice": map[string]string{"predict": fmt.Sprintf("ADVICE-%d", calls)}})
		return string(reply)
	}, WithSIMBABatchSize(3), WithSIMBAMaxSteps(1), WithSIMBANumCandidates(2), WithSIMBAMaxDemos(0), WithLLMConcurrency(1))
	program := simbaContextProgram(func(ctx context.Context, instruction string, id int) float64 {
		if r, ok := rollout.ID(ctx); ok {
			return float64(r)
		}
		return 0.5 // The baseline and every proposal tie on the minibatch and the full set.
	})
	_, err := s.CompileExamples(t.Context(), program, simbaExamples(3), simbaTableMetric)
	require.NoError(t, err)
	require.Len(t, s.search.winners, 2)
	require.Len(t, s.search.programs, 4)
	assert.NotEqual(t, s.search.programs[1].Modules["predict"].GetSignature().Instruction,
		s.search.programs[2].Modules["predict"].GetSignature().Instruction, "the tied proposals differ")
	assert.Equal(t, 1, s.search.winners[1].pool, "the first of the tied proposals wins")
	assert.Equal(t, "BASE", s.GetState().BestProgram.Modules["predict"].GetSignature().Instruction,
		"on the full set the baseline wins a tie with a later winner")
}

func TestSIMBAValidatesEvenlySpacedWinners(t *testing.T) {
	for _, tc := range []struct {
		winners, programs int
		want              []int
	}{
		{0, 7, []int{0}},
		{1, 4, []int{0, 1}},
		{8, 4, []int{0, 3, 5, 8}},
		{5, 3, []int{0, 2, 5}}, // 2.5 rounds to even, as Python's round does.
		{3, 3, []int{0, 2, 3}}, // 1.5 rounds to even.
		{4, 2, []int{0, 4}},
	} {
		assert.Equal(t, tc.want, simbaValidationIndices(tc.winners, tc.programs), "%d winners, %d programs", tc.winners, tc.programs)
	}
}

// simbaBlockingProgram scores score until it reaches example block, then waits
// for the context to end.
func simbaBlockingProgram(name string, score float64, block int) core.Program {
	return core.NewProgram(map[string]core.Module{}, func(ctx context.Context, inputs map[string]any) (map[string]any, error) {
		if inputs["id"].(int) == block {
			<-ctx.Done()
			return nil, ctx.Err()
		}
		return map[string]any{"answer": name, "score": score}, nil
	})
}

func TestSIMBACancellationReturnsOnlyFullyEvaluatedPrograms(t *testing.T) {
	original := simbaScoreProgram(func(string, int) float64 { return 0 })
	for _, tc := range []struct {
		name    string
		winners []core.Program
		want    string
	}{
		{"during the baseline", []core.Program{simbaBlockingProgram("baseline", 0.2, 1), simbaBlockingProgram("good", 0.9, -1)}, "original"},
		{"after the baseline and a better winner", []core.Program{simbaBlockingProgram("baseline", 0.2, -1),
			simbaBlockingProgram("good", 0.9, -1), simbaBlockingProgram("late", 1, 1)}, "good"},
		{"during a better winner", []core.Program{simbaBlockingProgram("baseline", 0.2, -1), simbaBlockingProgram("good", 1, 1)}, "baseline"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			ctx, cancel := context.WithTimeout(t.Context(), 50*time.Millisecond)
			defer cancel()
			s := NewSIMBA(WithSIMBANumCandidates(len(tc.winners) - 1))
			s.search = &simbaSearch{programs: tc.winners}
			for i := range tc.winners {
				s.search.winners = append(s.search.winners, simbaWinner{pool: i, step: i - 1})
			}
			got, err := s.validateWinners(ctx, original, simbaExamples(2), core.MetricScorer(simbaTableMetric))
			require.ErrorIs(t, err, context.DeadlineExceeded)
			if tc.want == "original" {
				assert.Same(t, original.Modules["predict"], got.Modules["predict"])
				return
			}
			out, err := got.Forward(t.Context(), map[string]any{"id": 0})
			require.NoError(t, err)
			assert.Equal(t, tc.want, out["answer"])
		})
	}
}

func TestSIMBAFailedScores(t *testing.T) {
	for _, failure := range []error{dspyerrors.ErrParseFailed, errUnscorable, context.DeadlineExceeded} {
		t.Run(failure.Error(), func(t *testing.T) {
			s := NewSIMBA(WithSIMBAMaxSteps(1), WithSIMBANumCandidates(2))
			program := simbaScoreProgram(func(string, int) float64 { return 1 })
			judge := core.ScorerFunc(func(_ context.Context, ex core.Example, _ map[string]any) (float64, error) {
				if ex.Inputs["id"].(int) < 11 {
					return 1, failure
				}
				return 1, nil
			})
			_, err := s.CompileWithScorer(t.Context(), program, simbaExamples(12), judge)
			require.NoError(t, err)
			state := s.GetState()
			require.Len(t, state.PerformanceLog, 1)
			assert.Equal(t, 1.0, state.PerformanceLog[0].RolloutScore)
			assert.Equal(t, []float64{1.0 / 12}, state.PerformanceLog[0].CandidateScores)
			assert.Equal(t, 1.0/12, state.BestScore)

			got, err := s.CompileWithScorer(t.Context(), program, simbaExamples(2), judge)
			require.ErrorIs(t, err, failure)
			assert.Same(t, program.Modules["predict"], got.Modules["predict"])
		})
	}
}

func TestSIMBARejectsMixedInvalidScores(t *testing.T) {
	for _, invalid := range []float64{-1, math.NaN(), math.Inf(1), math.Inf(-1)} {
		for _, phase := range []string{"rollout", "proposal", "validation"} {
			t.Run(fmt.Sprintf("%s/%v", phase, invalid), func(t *testing.T) {
				steps := 1
				if phase == "validation" {
					steps = 0
				}
				program := simbaContextProgram(func(ctx context.Context, _ string, id int) float64 {
					_, exploring := rollout.ID(ctx)
					if id == 0 && exploring == (phase == "rollout") {
						return invalid
					}
					return 1
				})
				s := NewSIMBA(WithSIMBAMaxSteps(steps))
				got, err := s.CompileExamples(t.Context(), program, simbaExamples(2), simbaTableMetric)
				require.ErrorContains(t, err, "finite nonnegative score")
				assert.Same(t, program.Modules["predict"], got.Modules["predict"])
				assert.Empty(t, s.GetState().PerformanceLog)
			})
		}
	}
}

type simbaWarnings struct {
	logging.Output
	messages []string
}

func (w *simbaWarnings) Write(entry logging.LogEntry) error {
	w.messages = append(w.messages, entry.Message)
	return nil
}

func TestSIMBAPartialFailureWarning(t *testing.T) {
	s := NewSIMBA(WithSIMBAMaxSteps(0))
	w := &simbaWarnings{}
	s.logger = logging.NewLogger(logging.Config{Severity: logging.WARN, Outputs: []logging.Output{w}})
	program := simbaScoreProgram(func(string, int) float64 { return 1 })
	judge := core.ScorerFunc(func(_ context.Context, ex core.Example, _ map[string]any) (float64, error) {
		if ex.Inputs["id"].(int) != 0 {
			return -1, errUnscorable
		}
		return 1, nil
	})
	_, err := s.CompileWithScorer(t.Context(), program, simbaExamples(4), judge)
	require.NoError(t, err)
	assert.Equal(t, 0.25, s.GetState().BestScore)
	require.Len(t, w.messages, 1)
	assert.Contains(t, w.messages[0], "3 of 4")
	assert.Contains(t, w.messages[0], "validation")
}

func TestSIMBAAdviceOnlyRequiresModel(t *testing.T) {
	defer core.SetDefaultLLM(core.GetDefaultLLM())
	defer core.SetTeacherLLM(core.GetTeacherLLM())
	core.SetDefaultLLM(nil)
	core.SetTeacherLLM(nil)
	program := simbaScoreProgram(func(string, int) float64 { return 1 })
	s := NewSIMBA(WithSIMBAMaxDemos(0), WithSIMBAMaxSteps(1))
	_, err := s.CompileExamples(t.Context(), program, simbaExamples(2), simbaTableMetric)
	require.ErrorContains(t, err, "teacher or default LLM")
}

func TestSIMBANoUsableDeployment(t *testing.T) {
	program := simbaContextProgram(func(ctx context.Context, _ string, _ int) float64 {
		if _, ok := rollout.ID(ctx); ok {
			return 0
		}
		return 1
	})
	judge := core.ScorerFunc(func(_ context.Context, _ core.Example, prediction map[string]any) (float64, error) {
		if prediction["score"].(float64) == 1 {
			return 0, errUnscorable
		}
		return 0, nil
	})
	s := NewSIMBA(WithSIMBAMaxSteps(2))
	got, err := s.CompileWithScorer(t.Context(), program, simbaExamples(2), judge)
	require.ErrorIs(t, err, errUnscorable)
	assert.Same(t, program.Modules["predict"], got.Modules["predict"])
	assert.Len(t, s.search.programs, 1)
	assert.Len(t, s.search.winners, 1)
	assert.Len(t, s.GetState().PerformanceLog, 2)
}

func TestSIMBAInvalidFinalistClearsBestResult(t *testing.T) {
	s := newSIMBAScript(simbaAdvice(map[string]string{"predict": "improve"}),
		WithSIMBAMaxSteps(1), WithSIMBABatchSize(1), WithSIMBANumCandidates(2), WithSIMBAMaxDemos(0))
	program := simbaContextProgram(func(ctx context.Context, instruction string, id int) float64 {
		if r, ok := rollout.ID(ctx); ok {
			return float64(r)
		}
		if instruction != "BASE" && id != s.search.order[0] {
			return -1 // Only the winner's full validation sees this example.
		}
		return 0.5
	})
	got, err := s.CompileExamples(t.Context(), program, simbaExamples(2), simbaTableMetric)
	require.ErrorContains(t, err, "during validation")
	assert.Same(t, program.Modules["predict"], got.Modules["predict"])
	state := s.GetState()
	assert.Zero(t, state.BestScore)
	assert.Zero(t, state.BestProgram)
	assert.Len(t, state.PerformanceLog, 1)
}

func TestSIMBASkipsBrokenFinalists(t *testing.T) {
	broken := core.NewProgram(nil, func(context.Context, map[string]any) (map[string]any, error) { return nil, errUnreachable })
	zero := simbaBlockingProgram("zero", 0, -1)
	good := simbaBlockingProgram("good", 1, -1)
	for _, programs := range [][]core.Program{{broken, zero}, {zero, broken, good}, {broken, broken}} {
		s := NewSIMBA()
		s.search = &simbaSearch{programs: programs}
		for i := range programs {
			s.search.winners = append(s.search.winners, simbaWinner{pool: i})
		}
		got, err := s.validateWinners(t.Context(), zero, simbaExamples(2), core.MetricScorer(simbaTableMetric))
		want, failure := programs[len(programs)-1].Forward(t.Context(), map[string]any{"id": 0})
		if failure != nil {
			require.ErrorIs(t, err, failure)
			continue
		}
		require.NoError(t, err)
		out, err := got.Forward(t.Context(), map[string]any{"id": 0})
		require.NoError(t, err)
		assert.Equal(t, want, out)
	}
}

func TestSIMBAFeedbackAndDemoText(t *testing.T) {
	const markup = "<answer>a && b > c</answer>"
	assert.Contains(t, simbaPromptFields(map[string]any{"outputs": map[string]string{"answer": markup}}), markup)
	program := simbaScoreProgram(func(string, int) float64 { return 1 })
	prefix := strings.Repeat("a", simbaDemoFieldMaxLen-1) + "界"
	call := simbaCall{name: "predict", inputs: map[string]any{"id": prefix + "x"}}
	_, err := NewSIMBA().appendDemo(t.Context(), program, simbaBucket{runs: []simbaRun{{score: 1, trace: []simbaCall{call}}}}, 0, 1)
	require.NoError(t, err)
	demos := program.Modules["predict"].(*modules.Predict).GetDemos()
	require.Len(t, demos, 1)
	assert.True(t, demos[0].Inputs["id"] == prefix+"\n\t\t... <TRUNCATED FOR BREVITY>")
}

func TestSIMBASearchErrorsReturnTheOriginalProgram(t *testing.T) {
	for _, tc := range []struct {
		name string
		want error
	}{{"deadline during rollouts", context.DeadlineExceeded}, {"all rollouts fail to parse", dspyerrors.ErrParseFailed}} {
		t.Run(tc.name, func(t *testing.T) {
			ctx, cancel := context.WithTimeout(t.Context(), 50*time.Millisecond)
			defer cancel()
			program := core.NewProgramWithForwardFactory(map[string]core.Module{"predict": modules.NewPredict(core.NewSignature(
				[]core.InputField{{Name: "id"}}, []core.OutputField{{Name: "answer"}}))},
				func(map[string]core.Module) func(context.Context, map[string]any) (map[string]any, error) {
					return func(ctx context.Context, _ map[string]any) (map[string]any, error) {
						if _, ok := rollout.ID(ctx); ok && tc.want == context.DeadlineExceeded {
							<-ctx.Done()
							return nil, ctx.Err()
						}
						if _, ok := rollout.ID(ctx); ok {
							return nil, dspyerrors.ErrParseFailed
						}
						return map[string]any{"score": 1.0}, nil
					}
				})
			s := newSIMBAScript(simbaAdvice(nil), WithSIMBABatchSize(2), WithSIMBANumCandidates(2))
			got, err := s.CompileExamples(ctx, program, simbaExamples(2), simbaTableMetric)
			require.ErrorIs(t, err, tc.want)
			assert.Same(t, program.Modules["predict"], got.Modules["predict"])
		})
	}
}

func TestSIMBADemoRemovalMatchesDSPyDistribution(t *testing.T) {
	s := NewSIMBA()
	s.rng = rand.New(rand.NewSource(1))
	const draws = 100000
	var total float64
	for range draws {
		total += float64(simbaFactDemosRemoved(s, 4, 2)) / draws
	}
	// E[distinct positions] for min(Poisson(0.5), 2) draws with replacement
	// from 2 demos: P(1) + 1.5 P(>=2). Drawing without replacement gives 0.484.
	assert.InDelta(t, 0.43857, total, 0.01)

	// Positions are shared: a predictor with fewer demos loses the same ones.
	program := simbaFactPredictors(4)
	short := program.Modules["second"].(*modules.Predict)
	short.SetDemos(short.Demos[:2])
	for range 50 {
		candidate := program.Clone()
		s.dropDemos(candidate)
		kept := func(name string) []any {
			var ids []any
			for _, demo := range candidate.Modules[name].(*modules.Predict).Demos {
				ids = append(ids, demo.Inputs["q"])
			}
			return ids
		}
		long := kept("first")
		require.Less(t, len(long), 4, "a predictor at max_demos always loses one")
		var expect []any
		for _, id := range long {
			if id.(int) < 2 {
				expect = append(expect, id)
			}
		}
		assert.Equal(t, expect, kept("second"))
	}
}

func TestSIMBAEpochsCoverTheDatasetBeforeRepeating(t *testing.T) {
	rng := rand.New(rand.NewSource(3))
	examples := simbaExamples(5)
	search := &simbaSearch{order: rng.Perm(5)}
	seen := map[int]int{}
	for range 2 {
		for _, example := range search.nextBatch(rng, examples, 2) {
			seen[example.Inputs["id"].(int)]++
		}
	}
	assert.Len(t, seen, 4, "two batches of one epoch never repeat an example")
	third := search.nextBatch(rng, examples, 2)
	assert.Len(t, third, 2, "the fifth example alone cannot fill a batch, so a new epoch starts")
	assert.Len(t, search.nextBatch(rng, examples, 9), 5, "a batch is at most the dataset")
}

// Run with -race: GetState must not race with any state Compile records.
func TestSIMBAGetStateDuringCompile(t *testing.T) {
	s := newSIMBAScript(simbaAdvice(nil), WithSIMBAMaxSteps(2), WithSIMBANumCandidates(2))
	scorer := core.ScorerFunc(func(_ context.Context, _ core.Example, prediction map[string]any) (float64, error) {
		time.Sleep(time.Millisecond) // Give the poller time to read while runs are scored.
		return prediction["score"].(float64), nil
	})
	done := make(chan struct{})
	polled := make(chan int)
	go func() {
		reads := 0
		for {
			select {
			case <-done:
				polled <- reads
				return
			default:
				state := s.GetState()
				_ = state.BestScore
				_ = len(state.PerformanceLog)
				reads++
			}
		}
	}()
	_, err := s.CompileWithScorer(t.Context(), simbaScoreProgram(func(string, int) float64 { return 0.5 }), simbaExamples(4), scorer)
	close(done)
	require.NoError(t, err)
	assert.Positive(t, <-polled)
	state := s.GetState()
	assert.Equal(t, 0.5, state.BestScore)
	require.Len(t, state.PerformanceLog, 2)
	assert.Len(t, state.PerformanceLog[0].CandidateScores, 3)
}

func TestSIMBACompileWithScorerHonorsLLMConcurrency(t *testing.T) {
	var mu sync.Mutex
	running, peak := 0, 0
	scorer := core.ScorerFunc(func(_ context.Context, _ core.Example, prediction map[string]any) (float64, error) {
		mu.Lock()
		running++
		peak = max(peak, running)
		mu.Unlock()
		time.Sleep(2 * time.Millisecond)
		mu.Lock()
		running--
		mu.Unlock()
		return prediction["score"].(float64), nil
	})
	s := newSIMBAScript(simbaAdvice(nil), WithSIMBAMaxSteps(2), WithSIMBANumCandidates(4), WithLLMConcurrency(2))
	_, err := s.CompileWithScorer(t.Context(), simbaScoreProgram(func(string, int) float64 { return 0.5 }), simbaExamples(8), scorer)
	require.NoError(t, err)
	assert.Equal(t, 2, peak, "rollouts, proposals, and validation share one limit")
}

// BenchmarkSIMBA measures the optimizer's own work in one default-size
// search: sampling, cloning, buckets, proposals, and validation.
func BenchmarkSIMBA(b *testing.B) {
	program := simbaContextProgram(func(ctx context.Context, instruction string, id int) float64 {
		if r, ok := rollout.ID(ctx); ok {
			return float64((r + id) % 2)
		}
		return float64(len(instruction)%7) / 6
	})
	examples := simbaExamples(64)
	for b.Loop() {
		s := newSIMBAScript(simbaAdvice(map[string]string{"predict": "Be precise."}))
		if _, err := s.CompileExamples(b.Context(), program, examples, simbaTableMetric); err != nil {
			b.Fatal(err)
		}
	}
}
