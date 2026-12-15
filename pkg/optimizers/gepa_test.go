package optimizers

import (
	"context"
	"fmt"
	"math"
	"math/rand"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/XiaoConstantine/dspy-go/internal/testutil"
	"github.com/XiaoConstantine/dspy-go/pkg/core"
	"github.com/XiaoConstantine/dspy-go/pkg/datasets"
	"github.com/XiaoConstantine/dspy-go/pkg/modules"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/mock"
	"github.com/stretchr/testify/require"
)

// Helper functions for setting up mock LLM responses.
func setupGEPAMockLLM(mockLLM *testutil.MockLLM) {
	// Setup generate_variations response
	mockLLM.On("Generate", mock.Anything, mock.MatchedBy(func(prompt string) bool {
		return containsAny(prompt, []string{"variations", "diverse"})
	}), mock.Anything).Return(&core.LLMResponse{
		Content: `1. Carefully analyze the input and provide detailed output.
2. Thoroughly examine the data and give comprehensive results.
3. Systematically process the information and deliver accurate outcomes.`,
	}, nil)

	// Setup crossover response
	mockLLM.On("Generate", mock.Anything, mock.MatchedBy(func(prompt string) bool {
		return containsAny(prompt, []string{"crossover", "offspring", "combine"})
	}), mock.Anything).Return(&core.LLMResponse{
		Content: `1. Analyze the input thoroughly and provide detailed, accurate results.
2. Examine the data carefully and deliver comprehensive, systematic outcomes.`,
	}, nil)

	// Setup mutation response
	mockLLM.On("Generate", mock.Anything, mock.MatchedBy(func(prompt string) bool {
		return containsAny(prompt, []string{"mutation", "mutate"})
	}), mock.Anything).Return(&core.LLMResponse{
		Content: `Precisely analyze the input and provide detailed, accurate results with careful attention.`,
	}, nil)

	// Setup reflection response
	mockLLM.On("Generate", mock.Anything, mock.MatchedBy(func(prompt string) bool {
		return containsAny(prompt, []string{"reflection", "analyze this instruction"})
	}), mock.Anything).Return(&core.LLMResponse{
		Content: `STRENGTHS:
- Clear and direct instruction
- Focuses on accuracy

WEAKNESSES:
- Could be more specific
- Lacks examples

SUGGESTIONS:
- Add concrete examples
- Specify output format

CONFIDENCE: 0.8`,
	}, nil)

	// Default response for any other prompts
	mockLLM.On("Generate", mock.Anything, mock.Anything, mock.Anything).Return(&core.LLMResponse{
		Content: "Default response for testing",
	}, nil)
}

func containsAny(s string, substrings []string) bool {
	for _, substr := range substrings {
		if strings.Contains(s, substr) {
			return true
		}
	}
	return false
}

// Mock metric for testing.
func mockMetric(expected, actual map[string]any) float64 {
	// Simple metric: return 1.0 if both have "output", 0.5 if only actual has it, 0.0 otherwise
	if _, expectedOk := expected["output"]; expectedOk {
		if _, actualOk := actual["output"]; actualOk {
			return 1.0
		}
		return 0.0
	}
	if _, actualOk := actual["output"]; actualOk {
		return 0.5
	}
	return 0.0
}

func newStaticCandidateTestModule(instruction string) *modules.Predict {
	p := modules.NewPredict(core.NewSignature([]core.InputField{{Name: "input"}}, []core.OutputField{{Name: "output"}}).WithInstruction(instruction)).WithTextOutput()
	p.SetLLM(&gepaLoopLLM{generate: func(string) (*core.LLMResponse, error) {
		return &core.LLMResponse{Content: "output: ok"}, nil
	}})
	return p
}

type countingDataset struct {
	examples    []core.Example
	index       int
	resetCalls  int
	nextCalls   int
	countsMutex sync.Mutex
}

func newCountingDataset(examples []core.Example) *countingDataset {
	return &countingDataset{examples: examples}
}

func (d *countingDataset) Next() (core.Example, bool) {
	d.countsMutex.Lock()
	defer d.countsMutex.Unlock()

	d.nextCalls++
	if d.index >= len(d.examples) {
		return core.Example{}, false
	}

	example := d.examples[d.index]
	d.index++
	return example, true
}

func (d *countingDataset) Reset() {
	d.countsMutex.Lock()
	defer d.countsMutex.Unlock()

	d.resetCalls++
	d.index = 0
}

func (d *countingDataset) counts() (resetCalls, nextCalls int) {
	d.countsMutex.Lock()
	defer d.countsMutex.Unlock()

	return d.resetCalls, d.nextCalls
}

type countingLLM struct {
	generateCalls int
}

func (c *countingLLM) Generate(context.Context, string, ...core.GenerateOption) (*core.LLMResponse, error) {
	c.generateCalls++
	return &core.LLMResponse{Content: "0.5"}, nil
}

func (c *countingLLM) GenerateWithJSON(context.Context, string, ...core.GenerateOption) (map[string]any, error) {
	return nil, nil
}

func (c *countingLLM) GenerateWithFunctions(context.Context, string, []map[string]any, ...core.GenerateOption) (map[string]any, error) {
	return nil, nil
}

func (c *countingLLM) CreateEmbedding(context.Context, string, ...core.EmbeddingOption) (*core.EmbeddingResult, error) {
	return nil, nil
}

func (c *countingLLM) CreateEmbeddings(context.Context, []string, ...core.EmbeddingOption) (*core.BatchEmbeddingResult, error) {
	return nil, nil
}

func (c *countingLLM) StreamGenerate(context.Context, string, ...core.GenerateOption) (*core.StreamResponse, error) {
	return nil, nil
}

func (c *countingLLM) GenerateWithContent(context.Context, []core.ContentBlock, ...core.GenerateOption) (*core.LLMResponse, error) {
	return nil, nil
}

func (c *countingLLM) StreamGenerateWithContent(context.Context, []core.ContentBlock, ...core.GenerateOption) (*core.StreamResponse, error) {
	return nil, nil
}

func (c *countingLLM) ProviderName() string {
	return "counting"
}

func (c *countingLLM) ModelID() string {
	return "counting"
}

func (c *countingLLM) Capabilities() []core.Capability {
	return []core.Capability{core.CapabilityCompletion}
}

func newCandidateEvaluationTestProgram(instruction string) core.Program {
	return core.NewProgramWithForwardFactory(map[string]core.Module{
		"alpha": newStaticCandidateTestModule(instruction),
	}, func(modules map[string]core.Module) func(context.Context, map[string]any) (map[string]any, error) {
		return func(context.Context, map[string]any) (map[string]any, error) {
			return map[string]any{
				"output": modules["alpha"].GetSignature().Instruction,
			}, nil
		}
	})
}

func newTwoModuleCandidateEvaluationTestProgram(alphaInstruction, betaInstruction string) core.Program {
	return core.NewProgramWithForwardFactory(map[string]core.Module{
		"alpha": newStaticCandidateTestModule(alphaInstruction),
		"beta":  newStaticCandidateTestModule(betaInstruction),
	}, func(modules map[string]core.Module) func(context.Context, map[string]any) (map[string]any, error) {
		return func(context.Context, map[string]any) (map[string]any, error) {
			return map[string]any{
				"output": modules["alpha"].GetSignature().Instruction + "|" + modules["beta"].GetSignature().Instruction,
			}, nil
		}
	})
}

// countingProgramMu guards the execution counters: GEPA runs a candidate's
// examples concurrently.
var countingProgramMu sync.Mutex

func newCountingCandidateEvaluationProgram(instruction string, executions *int) core.Program {
	return core.NewProgramWithForwardFactory(map[string]core.Module{
		"alpha": newStaticCandidateTestModule(instruction),
	}, func(modules map[string]core.Module) func(context.Context, map[string]any) (map[string]any, error) {
		return func(context.Context, map[string]any) (map[string]any, error) {
			countingProgramMu.Lock()
			*executions = *executions + 1
			countingProgramMu.Unlock()
			return map[string]any{
				"output": modules["alpha"].GetSignature().Instruction,
			}, nil
		}
	})
}

func newErrorCandidateEvaluationProgram(instruction string, executions *int, err error) core.Program {
	return core.NewProgramWithForwardFactory(map[string]core.Module{
		"alpha": newStaticCandidateTestModule(instruction),
	}, func(modules map[string]core.Module) func(context.Context, map[string]any) (map[string]any, error) {
		return func(context.Context, map[string]any) (map[string]any, error) {
			if executions != nil {
				countingProgramMu.Lock()
				*executions = *executions + 1
				countingProgramMu.Unlock()
			}
			return map[string]any{
				"output": modules["alpha"].GetSignature().Instruction,
			}, err
		}
	})
}

func exactOutputMetric(expected, actual map[string]any) float64 {
	if expected["output"] == actual["output"] {
		return 1.0
	}
	return 0.0
}

// Exercise the real Predict interceptor path with deterministic task outputs.
func newMetricFrontierPredictProgram(instruction string) core.Program {
	llm := &testutil.MockLLM{}
	for _, text := range []string{"elegant metaphor", "first specialist", "error specialist"} {
		llm.On("Generate", mock.Anything, mock.MatchedBy(func(prompt string) bool {
			return strings.Contains(prompt, text)
		}), mock.Anything).Return(&core.LLMResponse{Content: "output: " + text}, nil)
	}
	predict := modules.NewPredict(core.Signature{
		Instruction: instruction,
		Outputs:     []core.OutputField{{Field: core.NewField("output")}},
	}).WithTextOutput()
	predict.SetLLM(llm)
	return core.NewProgramWithForwardFactory(map[string]core.Module{"alpha": predict},
		func(modules map[string]core.Module) func(context.Context, map[string]any) (map[string]any, error) {
			return func(ctx context.Context, inputs map[string]any) (map[string]any, error) {
				module := modules["alpha"].(core.InterceptableModule)
				// Multiple module calls must not replace a candidate's batch scores.
				if _, err := module.ProcessWithInterceptors(ctx, inputs, nil); err != nil {
					return nil, err
				}
				return module.ProcessWithInterceptors(ctx, inputs, nil)
			}
		})
}

func TestGEPASelectionUsesPerExampleMetric(t *testing.T) {
	for _, strategy := range []string{"adaptive_pareto", "pareto"} {
		for _, mode := range []string{"plain", "predict", "resume", "validation", "validation_resume"} {
			t.Run(strategy+"/"+mode, func(t *testing.T) {
				validation := strings.HasPrefix(mode, "validation")
				resume := strings.HasSuffix(mode, "resume")
				llm := &testutil.MockLLM{}
				llm.On("Generate", mock.Anything, mock.Anything, mock.Anything).Return(&core.LLMResponse{
					Content: "1. first specialist\n2. error specialist",
				}, nil)
				config := DefaultGEPAConfig()
				require.Equal(t, "adaptive_pareto", config.SelectionStrategy)
				config.SelectionStrategy = strategy
				config.GenerationLLM = llm
				config.ReflectionLLM = llm
				config.MaxGenerations = 1
				config.RandomSeed = 31
				config.EvaluationBatchSize = 3
				if validation {
					config.ValidationExamples = []core.Example{{Outputs: map[string]any{"validation": true}}}
				}
				config.RunDir = t.TempDir()
				gepa, err := NewGEPA(config)
				require.NoError(t, err)
				// Selection is independent of proposal generation. Supply a retained
				// pool through an explicit checkpoint; fresh Compile clears state.
				gepa.state.PopulationHistory = []*Population{{Candidates: []*GEPACandidate{
					{ID: "compromise", ModuleName: "alpha", Instruction: "elegant metaphor"},
					{ID: "first", ModuleName: "alpha", Instruction: "first specialist"},
					{ID: "last", ModuleName: "alpha", Instruction: "error specialist"},
				}}}
				require.NoError(t, gepa.saveRunState())

				program := newCandidateEvaluationTestProgram("elegant metaphor")
				if mode != "plain" {
					program = newMetricFrontierPredictProgram("elegant metaphor")
				}
				// The high-average compromise is never best on any example. Two
				// specialists must both remain selectable, including the one that
				// loses on the last example and has a lower average.
				scores := map[string][]float64{
					"elegant metaphor": {0.7, 0.7, 0.7},
					"first specialist": {1, 1, 0},
					"error specialist": {0, 0, 1},
				}
				examples := []core.Example{
					{Outputs: map[string]any{"index": 0}},
					{Outputs: map[string]any{"index": 1}},
					{Outputs: map[string]any{"index": 2}},
				}
				metric := func(expected, actual map[string]any) float64 {
					if expected["validation"] == true {
						if actual["output"] == "elegant metaphor" {
							return 1
						}
						return 0
					}
					return scores[actual["output"].(string)][expected["index"].(int)]
				}
				_, err = gepa.Compile(context.Background(), program, datasets.NewSimpleDataset(examples), metric)
				require.NoError(t, err)
				state := gepa.GetOptimizationState()
				assert.Equal(t, "elegant metaphor", state.BestCandidate.Instruction)
				wantBest := 0.7
				if validation {
					wantBest = 1
				}
				assert.InDelta(t, wantBest, state.BestFitness, 1e-9)
				assert.False(t, state.ConvergenceStatus.IsConverged, "module calls must not trigger generation-0 convergence")
				for _, candidate := range gepa.CurrentPopulation().Candidates {
					assert.InDelta(t, gepa.state.GetCandidateValidationEvaluation(candidate.ID).AverageScore, candidate.Fitness, 1e-9,
						"retained candidates use comparable validation fitness")
				}

				// Evolve through the public API with mutation disabled, observing
				// which candidate's generation changes rather than a private helper.
				config.MutationRate = 0
				if resume {
					callsBefore := state.MetricCallCount()
					config.MaxGenerations = 2
					gepa, err = NewGEPA(config)
					require.NoError(t, err)
					_, err = gepa.Compile(context.Background(), program, datasets.NewSimpleDataset(examples), metric)
					require.NoError(t, err)
					// Per-example caches are not persisted; restoring the frontier
					// costs one full training/holdout pass, charged to the budget.
					expectedCalls := 9
					if validation {
						expectedCalls = 3
					}
					assert.Equal(t, callsBefore+expectedCalls, gepa.state.MetricCallCount())
				}
				counts := make(map[string]int)
				for step := 0; step < 300; step++ {
					counts[gepa.selectCandidateForUpdate(gepa.CurrentPopulation()).Instruction]++
				}
				if validation {
					assert.Equal(t, map[string]int{"elegant metaphor": 300}, counts, "holdout coverage takes precedence over training coverage")
				} else {
					assert.Zero(t, counts["elegant metaphor"], "a high average alone does not put a candidate on the frontier")
					assert.InDelta(t, 200, counts["first specialist"], 35, "sampling weight is the number of best-scoring examples")
					assert.InDelta(t, 100, counts["error specialist"], 35)
				}
			})
		}
	}
}

func TestGEPACompileConcurrentPredictKeepsMetricBest(t *testing.T) {
	for _, strategy := range []string{"adaptive_pareto", "tournament"} {
		for seed := int64(1); seed <= 8; seed++ {
			t.Run(fmt.Sprintf("%s/seed=%d", strategy, seed), func(t *testing.T) {
				llm := &testutil.MockLLM{}
				llm.On("Generate", mock.Anything, mock.Anything, mock.Anything).Return(&core.LLMResponse{
					Content: "1. elegant metaphor\n2. first specialist",
				}, nil)
				config := DefaultGEPAConfig()
				config.SelectionStrategy = strategy
				config.GenerationLLM = llm
				config.ReflectionLLM = llm
				config.MaxGenerations = 3
				config.MutationRate = 0
				config.RandomSeed = seed
				gepa, err := NewGEPA(config)
				require.NoError(t, err)
				examples := make([]core.Example, config.EvaluationBatchSize)
				for i := range examples {
					examples[i] = core.Example{Outputs: map[string]any{"index": i}}
				}
				metric := func(_, actual map[string]any) float64 {
					if actual["output"] == "error specialist" {
						return 0.25
					}
					return 0
				}
				compiled, err := gepa.Compile(context.Background(), newMetricFrontierPredictProgram("error specialist"), datasets.NewSimpleDataset(examples), metric)
				require.NoError(t, err)
				outputs, err := compiled.Execute(context.Background(), nil)
				require.NoError(t, err)
				assert.Equal(t, 0.25, metric(nil, outputs), "attractive prose cannot displace the metric winner")
				state := gepa.GetOptimizationState()
				assert.Equal(t, 0.25, state.BestFitness)
				assert.Equal(t, 2, state.CurrentGeneration, "module calls cannot stop optimization before evolution")
				assert.False(t, state.ConvergenceStatus.IsConverged)
				for _, candidate := range gepa.CurrentPopulation().Candidates {
					expected := 0.0
					if candidate.Instruction == "error specialist" {
						expected = 0.25
					}
					assert.Equal(t, expected, candidate.Fitness)
				}
			})
		}
	}
}

func TestGEPACompileStagnationCountsProposals(t *testing.T) {
	for _, tc := range []struct {
		name         string
		mutationRate float64
		proposal     string
		wantScore    float64
	}{
		{"default", DefaultGEPAConfig().MutationRate, "improved instruction", 1},
		{"skipped_then_improving", 0.3, "improved instruction", 1},
		{"rejected", 1, "weaker instruction", 0.25},
	} {
		t.Run(tc.name, func(t *testing.T) {
			config := DefaultGEPAConfig()
			config.RandomSeed = 4
			config.MutationRate = tc.mutationRate
			config.StagnationLimit = 3
			llm := &testutil.MockLLM{}
			llm.On("Generate", mock.Anything, mock.MatchedBy(func(prompt string) bool {
				return strings.HasPrefix(prompt, "You are improving a GEPA instruction")
			}), mock.Anything).Return(&core.LLMResponse{Content: tc.proposal}, nil)
			config.GenerationLLM = llm
			config.ReflectionLLM = llm
			metric := func(_, actual map[string]any) float64 {
				switch actual["output"] {
				case "initial instruction":
					return 0.25
				case "improved instruction":
					return 1
				default:
					return 0
				}
			}
			gepa, err := NewGEPA(config)
			require.NoError(t, err)
			compiled, err := gepa.Compile(context.Background(), newCandidateEvaluationTestProgram("initial instruction"),
				datasets.NewSimpleDataset([]core.Example{{}}), metric)
			require.NoError(t, err)
			output, err := compiled.Execute(context.Background(), nil)
			require.NoError(t, err)
			assert.Equal(t, tc.wantScore, metric(nil, output))
			state := gepa.GetOptimizationState()
			switch tc.name {
			case "default":
				require.Greater(t, len(state.PopulationHistory), 1)
				assert.Equal(t, 1.0, state.PopulationHistory[1].BestFitness, "the default loop must attempt a proposal on its first update")
				assert.Equal(t, 1, state.CurrentGeneration)
			case "rejected":
				assert.Equal(t, config.StagnationLimit, state.CurrentGeneration, "rejected proposals still count toward convergence")
				assert.True(t, state.ConvergenceStatus.IsConverged)
			default:
				assert.Zero(t, state.ConvergenceStatus.StagnationCount, "skipping mutation is not a failed improvement attempt")
			}
			stagnation := state.ConvergenceStatus.StagnationCount
			for range 3 {
				gepa.HasConverged()
			}
			assert.Equal(t, stagnation, state.ConvergenceStatus.StagnationCount, "observing convergence must not advance its counter")
		})
	}
}

func TestNewGEPA(t *testing.T) {
	// Set up mock LLM
	mockLLM := &testutil.MockLLM{}
	setupGEPAMockLLM(mockLLM)
	core.SetDefaultLLM(mockLLM)

	config := &GEPAConfig{
		MaxGenerations: 5,
		MutationRate:   0.3,
	}

	gepa, err := NewGEPA(config)
	require.NoError(t, err)
	require.NotNil(t, gepa)

	assert.Equal(t, config.MaxGenerations, gepa.config.MaxGenerations)
	assert.NotNil(t, gepa.state)
}

func TestNewGEPA_UsesConfiguredLLMOverrides(t *testing.T) {
	generationLLM := &testutil.MockLLM{}
	reflectionLLM := &testutil.MockLLM{}
	setupGEPAMockLLM(generationLLM)
	setupGEPAMockLLM(reflectionLLM)

	config := &GEPAConfig{
		MaxGenerations: 5,
		GenerationLLM:  generationLLM,
		ReflectionLLM:  reflectionLLM,
	}

	gepa, err := NewGEPA(config)
	require.NoError(t, err)
	require.NotNil(t, gepa)

	assert.Same(t, reflectionLLM, gepa.reflectionLLM)
}

func TestDefaultGEPAConfig(t *testing.T) {
	config := DefaultGEPAConfig()
	require.NotNil(t, config)

	assert.Equal(t, 1000, config.MaxGenerations)
	assert.Equal(t, 1.0, config.MutationRate)
	assert.Equal(t, 3, config.TournamentSize)
	assert.Equal(t, componentSelectionRoundRobin, config.ComponentSelection)
	assert.Equal(t, 5, config.MaxMergeInvocations)
	assert.Equal(t, 1000, config.MaxMetricCalls)
	assert.True(t, config.SkipPerfectScore)
	assert.Equal(t, 1.0, config.PerfectScore)
	assert.Zero(t, config.ScoreThreshold)
	assert.Zero(t, config.MaxRuntime)
	assert.Empty(t, config.RunDir)
	assert.Empty(t, config.StopCallbacks)
	assert.Zero(t, config.RandomSeed)
	assert.Nil(t, config.FeedbackEvaluator)
	assert.False(t, config.AddFormatFailureAsFeedback)
}

func TestSaveAndLoadRunStateRoundTrip(t *testing.T) {
	runDir := t.TempDir()

	candidate := &GEPACandidate{
		ID:          "candidate-a",
		ModuleName:  "alpha",
		Instruction: "alpha improved",
		ComponentTexts: map[string]string{
			"alpha": "alpha improved",
		},
		Fitness:    1.0,
		Generation: 2,
	}

	gepa := &GEPA{
		config: &GEPAConfig{RunDir: runDir},
		state:  NewGEPAState(),
	}
	gepa.state.CurrentGeneration = 2
	gepa.state.MetricCalls = 7
	gepa.state.LastValidatedGeneration = 1
	gepa.state.BestCandidate = CloneCandidate(candidate)
	gepa.state.BestFitness = 1.0
	gepa.state.PopulationHistory = []*Population{{
		Generation: 2,
		Candidates: []*GEPACandidate{candidate},
	}}
	program := newMetricFrontierPredictProgram("first specialist")
	gepa.installInterceptors(program)
	ctx := context.WithValue(gepa.withGEPAState(t.Context()), candidateIDKey, candidate.ID)
	_, err := program.Execute(ctx, nil)
	require.NoError(t, err)

	require.NoError(t, gepa.saveRunState())
	require.Len(t, gepa.state.GetTracesForCandidate(candidate.ID), 2)
	checkpoint, err := os.ReadFile(gepa.runStatePath())
	require.NoError(t, err)
	for _, field := range []string{"execution_traces", "reflection_data", "execution_times"} {
		assert.NotContains(t, string(checkpoint), field)
	}

	resumed := &GEPA{
		config: &GEPAConfig{RunDir: runDir},
		state:  NewGEPAState(),
	}
	loaded, err := resumed.loadRunState()
	require.NoError(t, err)
	assert.True(t, loaded)
	assert.Equal(t, 2, resumed.state.CurrentGeneration)
	assert.Equal(t, 7, resumed.state.MetricCalls)
	assert.Empty(t, resumed.state.GetTracesForCandidate(candidate.ID))
	assert.Equal(t, 2, resumed.state.CandidateMetrics[candidate.ID].SuccessCount)
	resumed.state.AddTrace(&ExecutionTrace{CandidateID: candidate.ID, ModuleName: "alpha"})
	assert.Equal(t, 3, resumed.state.CandidateMetrics[candidate.ID].TotalEvaluations)
	assert.Equal(t, 1, resumed.state.LastValidatedGeneration)
	require.NotNil(t, resumed.state.BestCandidate)
	assert.Equal(t, "candidate-a", resumed.state.BestCandidate.ID)
	require.Len(t, resumed.state.PopulationHistory, 1)
	require.Len(t, resumed.state.PopulationHistory[0].Candidates, 1)
	assert.Equal(t, "candidate-a", resumed.state.PopulationHistory[0].Candidates[0].ID)
	assert.Empty(t, resumed.state.StopReason)
	assert.NotNil(t, resumed.state.candidateEvaluations)
	assert.NotNil(t, resumed.state.evaluationCaseCache)
}

func TestLoadRunStateRejectsUnsupportedVersions(t *testing.T) {
	runDir := t.TempDir()
	path := filepath.Join(runDir, "gepa_state.json")

	writeSnapshot := func(version int) error {
		rendered := fmt.Sprintf(`{"version":%d,"state":{"current_generation":1}}`, version)
		return os.WriteFile(path, []byte(rendered), 0o644)
	}

	gepa := &GEPA{
		config: &GEPAConfig{RunDir: runDir},
		state:  NewGEPAState(),
	}

	require.NoError(t, writeSnapshot(gepaRunStateVersion+1))
	loaded, err := gepa.loadRunState()
	require.Error(t, err)
	assert.False(t, loaded)
	assert.Contains(t, err.Error(), "newer than supported version")

	require.NoError(t, writeSnapshot(gepaRunStateVersion-1))
	loaded, err = gepa.loadRunState()
	require.Error(t, err)
	assert.False(t, loaded)
	assert.Contains(t, err.Error(), "older than supported version")
}

func TestNewGEPAHonorsRandomSeed(t *testing.T) {
	mockLLM := &testutil.MockLLM{}

	originalDefault := core.GetDefaultLLM()
	originalTeacher := core.GetTeacherLLM()
	core.SetDefaultLLM(mockLLM)
	core.GlobalConfig.TeacherLLM = mockLLM
	t.Cleanup(func() {
		core.SetDefaultLLM(originalDefault)
		core.GlobalConfig.TeacherLLM = originalTeacher
	})

	configA := DefaultGEPAConfig()
	configA.RandomSeed = 123
	gepaA, err := NewGEPA(configA)
	require.NoError(t, err)

	configB := DefaultGEPAConfig()
	configB.RandomSeed = 123
	gepaB, err := NewGEPA(configB)
	require.NoError(t, err)

	require.NotNil(t, gepaA.rng)
	require.NotNil(t, gepaB.rng)
	assert.Equal(t, gepaA.rng.Int63(), gepaB.rng.Int63())
	assert.Equal(t, gepaA.rng.Int63(), gepaB.rng.Int63())
}

func TestDefaultMultiObjectiveWeights(t *testing.T) {
	weights := DefaultMultiObjectiveWeights()
	require.Len(t, weights, 7)
	assert.Equal(t, 0.25, weights[objectiveSuccess])
	assert.Equal(t, 0.20, weights[objectiveQuality])
	assert.Equal(t, 0.15, weights[objectiveEfficiency])
	assert.Equal(t, 0.15, weights[objectiveRobustness])
	assert.Equal(t, 0.15, weights[objectiveGeneralization])
	assert.Equal(t, 0.05, weights[objectiveDiversity])
	assert.Equal(t, 0.05, weights[objectiveInnovation])

	weights[objectiveSuccess] = 0
	assert.Equal(t, 0.25, DefaultMultiObjectiveWeights()[objectiveSuccess])
}

func TestGEPAState(t *testing.T) {
	state := NewGEPAState()
	require.NotNil(t, state)

	assert.Equal(t, 0, state.CurrentGeneration)
	assert.Equal(t, 0.0, state.BestFitness)
	assert.True(t, math.IsInf(state.BestValidationFitness, -1))
	assert.NotNil(t, state.PopulationHistory)
	assert.NotNil(t, state.ExecutionTraces)
	assert.NotNil(t, state.CandidateMetrics)
	assert.NotNil(t, state.candidateValidationEvals)
	assert.NotNil(t, state.ValidationFrontier)
	assert.NotNil(t, state.ValidationCoverage)
	assert.NotNil(t, state.PerformedMerges)

	// Test adding trace
	trace := &ExecutionTrace{
		CandidateID: "test-id",
		ModuleName:  "test-module",
		Success:     true,
		Duration:    time.Millisecond * 100,
	}

	state.AddTrace(trace)

	traces := state.GetTracesForCandidate("test-id")
	assert.Len(t, traces, 1)
	assert.Equal(t, "test-id", traces[0].CandidateID)
}

func TestPopulationManagement(t *testing.T) {
	// Set up mock LLM
	mockLLM := &testutil.MockLLM{}
	setupGEPAMockLLM(mockLLM)
	core.SetDefaultLLM(mockLLM)

	config := &GEPAConfig{
		MaxGenerations: 3,
	}

	gepa, err := NewGEPA(config)
	require.NoError(t, err)

	err = gepa.initializePopulation(context.Background(), map[string]string{"test_module": "Process the input and provide output."})
	require.NoError(t, err)

	population := gepa.getCurrentPopulation()
	require.NotNil(t, population)
	assert.Equal(t, 0, population.Generation)
	assert.Len(t, population.Candidates, 1)

	// Verify candidates were created properly
	for _, candidate := range population.Candidates {
		assert.NotEmpty(t, candidate.ID)
		assert.NotEmpty(t, candidate.Instruction)
		assert.Equal(t, "test_module", candidate.ModuleName)
		require.Contains(t, candidate.ComponentTexts, "test_module")
		assert.Equal(t, candidate.Instruction, candidate.ComponentTexts["test_module"])
		assert.Equal(t, 0, candidate.Generation)
	}
}

func TestApplyComponentTextsUpdatesWholeProgram(t *testing.T) {
	program := core.Program{
		Modules: map[string]core.Module{
			"alpha": newStaticCandidateTestModule("alpha base"),
			"beta":  newStaticCandidateTestModule("beta base"),
		},
	}

	candidate := &GEPACandidate{
		ID:          "candidate-whole-program",
		ModuleName:  "alpha",
		Instruction: "alpha tuned",
		ComponentTexts: map[string]string{
			"alpha": "alpha tuned",
			"beta":  "beta tuned",
		},
	}

	modified := applyComponentTexts(program, cloneCandidateComponentTexts(candidate))
	assert.Equal(t, "alpha tuned", modified.Modules["alpha"].GetSignature().Instruction)
	assert.Equal(t, "beta tuned", modified.Modules["beta"].GetSignature().Instruction)
}

func TestEvaluateCandidateWithAdapterCapturesExampleResults(t *testing.T) {
	gepa := &GEPA{
		config: DefaultGEPAConfig(),
		state:  NewGEPAState(),
	}

	examples := []core.Example{
		{Outputs: map[string]any{"output": "alpha tuned"}},
		{Outputs: map[string]any{"output": "alpha tuned"}},
	}
	adapter := newGEPAScorerAdapter(newCandidateEvaluationTestProgram("alpha base"), examples, core.MetricScorer(exactOutputMetric), false)

	candidate := &GEPACandidate{
		ID:          "alpha-candidate",
		ModuleName:  "alpha",
		Instruction: "alpha tuned",
	}

	evaluation := gepa.evaluateCandidateWithAdapter(context.Background(), candidate, adapter)
	require.NotNil(t, evaluation)
	assert.Equal(t, candidate, evaluation.Candidate)
	assert.Equal(t, 2.0, evaluation.TotalScore)
	assert.Equal(t, 1.0, evaluation.AverageScore)
	require.Len(t, evaluation.Cases, 2)
	for _, evalCase := range evaluation.Cases {
		assert.NoError(t, evalCase.Err)
		assert.Equal(t, "alpha tuned", evalCase.Outputs["output"])
		assert.Equal(t, 1.0, evalCase.Score)
	}
}

func TestEvaluateCandidateWithAdapterCapturesMetricFeedback(t *testing.T) {
	gepa := &GEPA{
		config: DefaultGEPAConfig(),
		state:  NewGEPAState(),
	}
	gepa.config.FeedbackEvaluator = GEPAFeedbackEvaluatorFunc(func(_ context.Context, expected, actual map[string]any, info *GEPAFeedbackContext) *GEPAFeedback {
		return &GEPAFeedback{
			Feedback:        fmt.Sprintf("expected %v but got %v", expected["output"], actual["output"]),
			TargetComponent: info.Candidate.ModuleName,
			Metadata: map[string]any{
				"source": "test",
			},
		}
	})

	examples := []core.Example{
		{Outputs: map[string]any{"output": "alpha expected"}},
	}
	adapter := newGEPAScorerAdapter(newCandidateEvaluationTestProgram("alpha base"), examples, core.MetricScorer(exactOutputMetric), false)

	candidate := &GEPACandidate{
		ID:          "alpha-feedback-candidate",
		ModuleName:  "alpha",
		Instruction: "alpha tuned",
	}

	evaluation := gepa.evaluateCandidateWithAdapter(context.Background(), candidate, adapter)
	require.NotNil(t, evaluation)
	require.Len(t, evaluation.Cases, 1)
	assert.Equal(t, "expected alpha expected but got alpha tuned", evaluation.Cases[0].Feedback)
	assert.Equal(t, "alpha", evaluation.Cases[0].FeedbackTarget)
	assert.Equal(t, "test", evaluation.Cases[0].FeedbackMetadata["source"])
	_, successes, ok := strings.Cut(gepa.buildReflectionMutationPrompt(candidate, evaluation), "Representative Successes:")
	require.True(t, ok)
	assert.Contains(t, successes, "Feedback Target: alpha")
	assert.Contains(t, successes, "Feedback: expected alpha expected but got alpha tuned")
}

func TestEvaluateCandidateWithAdapterAddsFormatFailureFeedback(t *testing.T) {
	gepa := &GEPA{
		config: DefaultGEPAConfig(),
		state:  NewGEPAState(),
	}
	gepa.config.AddFormatFailureAsFeedback = true

	examples := []core.Example{
		{Outputs: map[string]any{"output": "alpha tuned"}},
	}
	adapter := newGEPAScorerAdapter(
		newErrorCandidateEvaluationProgram("alpha base", nil, fmt.Errorf("parse failed: invalid json")),
		examples,
		core.MetricScorer(exactOutputMetric), false,
	)

	candidate := &GEPACandidate{
		ID:          "alpha-error-candidate",
		ModuleName:  "alpha",
		Instruction: "alpha tuned",
	}

	evaluation := gepa.evaluateCandidateWithAdapter(context.Background(), candidate, adapter)
	require.NotNil(t, evaluation)
	require.Len(t, evaluation.Cases, 1)
	assert.Error(t, evaluation.Cases[0].Err)
	assert.Contains(t, evaluation.Cases[0].Feedback, "Execution failure: parse failed: invalid json")
	assert.Equal(t, "alpha", evaluation.Cases[0].FeedbackTarget)
	prompt := gepa.buildReflectionMutationPrompt(candidate, evaluation)
	assert.Contains(t, prompt, "Error Cases: 1")
	assert.Contains(t, prompt, "Error: parse failed: invalid json")
	assert.Contains(t, prompt, "Feedback Target: alpha")
	assert.Contains(t, prompt, "Feedback: Execution failure: parse failed: invalid json")
	assert.NotContains(t, prompt, "Representative Successes:")
}

func TestEvaluateCandidateWithAdapterCachesEquivalentCandidateContent(t *testing.T) {
	gepa := &GEPA{
		config: DefaultGEPAConfig(),
		state:  NewGEPAState(),
	}
	gepa.config.FeedbackEvaluator = GEPAFeedbackEvaluatorFunc(func(_ context.Context, expected, actual map[string]any, _ *GEPAFeedbackContext) *GEPAFeedback {
		return &GEPAFeedback{
			Feedback: fmt.Sprintf("expected %v but got %v", expected["output"], actual["output"]),
		}
	})

	executions := 0
	program := newCountingCandidateEvaluationProgram("alpha base", &executions)
	examples := []core.Example{
		{
			Inputs:  map[string]any{"input": "one"},
			Outputs: map[string]any{"output": "alpha tuned"},
		},
		{
			Inputs:  map[string]any{"input": "two"},
			Outputs: map[string]any{"output": "alpha tuned"},
		},
	}
	adapter := newGEPAScorerAdapter(program, examples, core.MetricScorer(exactOutputMetric), false)

	first := &GEPACandidate{
		ID:          "candidate-a",
		ModuleName:  "alpha",
		Instruction: "alpha tuned",
	}
	second := &GEPACandidate{
		ID:          "candidate-b",
		ModuleName:  "alpha",
		Instruction: "alpha tuned",
	}

	firstEvaluation := gepa.evaluateCandidateWithAdapter(context.Background(), first, adapter)
	require.NotNil(t, firstEvaluation)
	assert.Equal(t, 2, executions)

	secondEvaluation := gepa.evaluateCandidateWithAdapter(context.Background(), second, adapter)
	require.NotNil(t, secondEvaluation)
	assert.Equal(t, 2, executions)
	assert.Equal(t, 1.0, secondEvaluation.AverageScore)
	require.Len(t, secondEvaluation.Cases, 2)
	assert.Equal(t, "expected alpha tuned but got alpha tuned", secondEvaluation.Cases[0].Feedback)
}

func TestEvaluateCandidateWithAdapterReusesCachedCasesAcrossSubsetAdapters(t *testing.T) {
	gepa := &GEPA{
		config: DefaultGEPAConfig(),
		state:  NewGEPAState(),
	}

	executions := 0
	program := newCountingCandidateEvaluationProgram("alpha base", &executions)
	examples := []core.Example{
		{
			Inputs:  map[string]any{"input": "one"},
			Outputs: map[string]any{"output": "alpha tuned"},
		},
		{
			Inputs:  map[string]any{"input": "two"},
			Outputs: map[string]any{"output": "alpha tuned"},
		},
	}
	adapter := newGEPAScorerAdapter(program, examples, core.MetricScorer(exactOutputMetric), false)

	candidate := &GEPACandidate{
		ID:          "candidate-a",
		ModuleName:  "alpha",
		Instruction: "alpha tuned",
	}

	fullEvaluation := gepa.evaluateCandidateWithAdapter(context.Background(), candidate, adapter)
	require.NotNil(t, fullEvaluation)
	assert.Equal(t, 2, executions)

	subsetEvaluation := gepa.evaluateCandidateWithAdapter(context.Background(), candidate, adapter.withBatch(adapter.batch[1:]))
	require.NotNil(t, subsetEvaluation)
	assert.Equal(t, 2, executions)
	require.Len(t, subsetEvaluation.Cases, 1)
	assert.Equal(t, "alpha tuned", subsetEvaluation.Cases[0].Outputs["output"])
}

func TestEvaluateCandidateWithAdapterCountsOnlyUncachedMetricCalls(t *testing.T) {
	gepa := &GEPA{
		config: DefaultGEPAConfig(),
		state:  NewGEPAState(),
	}

	executions := 0
	program := newCountingCandidateEvaluationProgram("alpha base", &executions)
	examples := []core.Example{
		{
			Inputs:  map[string]any{"input": "one"},
			Outputs: map[string]any{"output": "alpha tuned"},
		},
		{
			Inputs:  map[string]any{"input": "two"},
			Outputs: map[string]any{"output": "alpha tuned"},
		},
	}
	adapter := newGEPAScorerAdapter(program, examples, core.MetricScorer(exactOutputMetric), false)

	first := &GEPACandidate{
		ID:          "candidate-a",
		ModuleName:  "alpha",
		Instruction: "alpha tuned",
	}
	second := &GEPACandidate{
		ID:          "candidate-b",
		ModuleName:  "alpha",
		Instruction: "alpha tuned",
	}

	gepa.evaluateCandidateWithAdapter(context.Background(), first, adapter)
	assert.Equal(t, 2, gepa.state.MetricCallCount())

	gepa.evaluateCandidateWithAdapter(context.Background(), second, adapter)
	assert.Equal(t, 2, gepa.state.MetricCallCount())
	assert.Equal(t, 2, executions)
}

func TestCandidateInstructionForModule(t *testing.T) {
	candidate := &GEPACandidate{
		ModuleName:  "alpha",
		Instruction: "alpha inline",
		ComponentTexts: map[string]string{
			"alpha": "alpha mapped",
			"beta":  "beta mapped",
		},
	}

	assert.Equal(t, "alpha mapped", candidateInstructionForModule(candidate, "alpha"))
	assert.Equal(t, "beta mapped", candidateInstructionForModule(candidate, "beta"))
	assert.Equal(t, "", candidateInstructionForModule(candidate, "gamma"))
	assert.Equal(t, "", candidateInstructionForModule(candidate, ""))

	inlineOnly := &GEPACandidate{
		ModuleName:  "alpha",
		Instruction: "alpha inline",
	}
	assert.Equal(t, "alpha inline", candidateInstructionForModule(inlineOnly, "alpha"))
}

func TestSelectComponentsForUpdateRoundRobinCyclesModules(t *testing.T) {
	gepa := &GEPA{
		config: DefaultGEPAConfig(),
		state:  NewGEPAState(),
		rng:    rand.New(rand.NewSource(1)),
	}
	gepa.config.ComponentSelection = componentSelectionRoundRobin

	candidate := &GEPACandidate{
		ID:          "candidate",
		ModuleName:  "alpha",
		Instruction: "alpha base",
		ComponentTexts: map[string]string{
			"alpha": "alpha base",
			"beta":  "beta base",
		},
	}

	first := gepa.selectComponentsForUpdate(candidate)
	require.Equal(t, []string{"alpha"}, first.modules)
	assert.Equal(t, 1, first.nextCursor)

	candidate.Metadata = map[string]any{gepaComponentSelectionCursorMetadataKey: first.nextCursor}
	second := gepa.selectComponentsForUpdate(candidate)
	require.Equal(t, []string{"beta"}, second.modules)
	assert.Equal(t, 0, second.nextCursor)
}

func TestRandomComponentSelection(t *testing.T) {
	g := &GEPA{config: DefaultGEPAConfig(), rng: rand.New(rand.NewSource(42))}
	g.config.ComponentSelection = componentSelectionRandom
	candidate := &GEPACandidate{ModuleName: "alpha", Instruction: "first"}
	require.Equal(t, []string{"alpha"}, g.selectComponentsForUpdate(candidate).modules)
	candidate.ComponentTexts = map[string]string{"beta": "second"}
	candidate.Metadata = map[string]any{gepaComponentSelectionCursorMetadataKey: 1}
	seen := map[string]bool{}
	for range 16 {
		plan := g.selectComponentsForUpdate(candidate)
		require.Len(t, plan.modules, 1)
		require.Equal(t, 1, plan.nextCursor)
		seen[plan.modules[0]] = true
	}
	require.Equal(t, map[string]bool{"alpha": true, "beta": true}, seen)
}

func TestMergeBudgetBoundaries(t *testing.T) {
	state := NewGEPAState()
	require.True(t, state.RecordMergeInvocation("first", 1))
	require.False(t, state.MergeBudgetAvailable(1))
	require.False(t, state.RecordMergeInvocation("next", 1))
	require.True(t, state.MergeBudgetAvailable(0))
	require.True(t, state.RecordMergeInvocation("next", 0))
	require.False(t, state.RecordMergeInvocation("next", 0))
	require.Equal(t, 2, state.MergeInvocations)
}

func TestSelectComponentsForUpdateAllReturnsAllModules(t *testing.T) {
	gepa := &GEPA{
		config: DefaultGEPAConfig(),
		state:  NewGEPAState(),
		rng:    rand.New(rand.NewSource(1)),
	}
	gepa.config.ComponentSelection = componentSelectionAll

	candidate := &GEPACandidate{
		ID:          "candidate",
		ModuleName:  "alpha",
		Instruction: "alpha base",
		ComponentTexts: map[string]string{
			"alpha": "alpha base",
			"beta":  "beta base",
		},
	}

	selection := gepa.selectComponentsForUpdate(candidate)
	assert.Equal(t, []string{"alpha", "beta"}, selection.modules)
	assert.Equal(t, 0, selection.nextCursor)
}

func TestApplyBestCandidateUsesWholeProgramState(t *testing.T) {
	gepa := &GEPA{state: NewGEPAState()}

	bestCandidate := &GEPACandidate{
		ID:          "best-whole-program",
		ModuleName:  "alpha",
		Instruction: "alpha tuned",
		ComponentTexts: map[string]string{
			"alpha": "alpha tuned",
			"beta":  "beta tuned",
		},
		Fitness: 0.9,
	}

	gepa.state.BestCandidate = bestCandidate
	gepa.state.PopulationHistory = []*Population{{
		Candidates: []*GEPACandidate{bestCandidate},
	}}

	program := core.Program{
		Modules: map[string]core.Module{
			"alpha": newStaticCandidateTestModule("alpha base"),
			"beta":  newStaticCandidateTestModule("beta base"),
		},
	}

	modified := gepa.applyBestCandidate(program)
	assert.Equal(t, "alpha tuned", modified.Modules["alpha"].GetSignature().Instruction)
	assert.Equal(t, "beta tuned", modified.Modules["beta"].GetSignature().Instruction)
}

func TestApplyBestCandidatePrefersValidationWinner(t *testing.T) {
	gepa := &GEPA{
		config: DefaultGEPAConfig(),
		state:  NewGEPAState(),
	}

	trainBest := &GEPACandidate{
		ID:          "train-best",
		ModuleName:  "alpha",
		Instruction: "alpha train",
		ComponentTexts: map[string]string{
			"alpha": "alpha train",
			"beta":  "beta base",
		},
		Fitness: 0.95,
	}
	validationBest := &GEPACandidate{
		ID:          "validation-best",
		ModuleName:  "alpha",
		Instruction: "alpha val",
		ComponentTexts: map[string]string{
			"alpha": "alpha val",
			"beta":  "beta val",
		},
		Fitness: 0.70,
	}
	gepa.state.BestCandidate = trainBest
	gepa.state.BestValidationCandidate = validationBest
	gepa.state.BestValidationFitness = 0.90
	gepa.state.PopulationHistory = []*Population{{
		Candidates: []*GEPACandidate{trainBest, validationBest},
	}}
	gepa.state.SetCandidateValidationEvaluations(map[string]*gepaCandidateEvaluation{
		"train-best":      {AverageScore: 0.10},
		"validation-best": {AverageScore: 0.90},
	})

	program := core.Program{
		Modules: map[string]core.Module{
			"alpha": newStaticCandidateTestModule("alpha base"),
			"beta":  newStaticCandidateTestModule("beta base"),
		},
	}

	modified := gepa.applyBestCandidate(program)
	assert.Equal(t, "alpha val", modified.Modules["alpha"].GetSignature().Instruction)
	assert.Equal(t, "beta val", modified.Modules["beta"].GetSignature().Instruction)
}

func TestPrepareOptimizationDatasetsUsesValidationSplit(t *testing.T) {
	gepa := &GEPA{
		config: DefaultGEPAConfig(),
		state:  NewGEPAState(),
		rng:    rand.New(rand.NewSource(1)),
	}
	gepa.config.ValidationSplit = 0.4

	dataset := newCountingDataset([]core.Example{
		{Outputs: map[string]any{"output": "one"}},
		{Outputs: map[string]any{"output": "two"}},
		{Outputs: map[string]any{"output": "three"}},
		{Outputs: map[string]any{"output": "four"}},
		{Outputs: map[string]any{"output": "five"}},
	})

	trainDataset, validationExamples, err := gepa.prepareOptimizationDatasets(dataset)
	require.NoError(t, err)

	trainExamples := core.DatasetToSlice(trainDataset)
	require.Len(t, trainExamples, 3)
	require.Len(t, validationExamples, 2)

	seen := make(map[string]int)
	for _, example := range trainExamples {
		seen[example.Outputs["output"].(string)]++
	}
	for _, example := range validationExamples {
		seen[example.Outputs["output"].(string)]++
	}
	assert.Len(t, seen, 5)
	assert.Equal(t, 1, seen["one"])
	assert.Equal(t, 1, seen["two"])
	assert.Equal(t, 1, seen["three"])
	assert.Equal(t, 1, seen["four"])
	assert.Equal(t, 1, seen["five"])

	validationOutputs := []string{
		validationExamples[0].Outputs["output"].(string),
		validationExamples[1].Outputs["output"].(string),
	}
	assert.NotEqual(t, []string{"four", "five"}, validationOutputs)
}

func TestPrepareOptimizationDatasetsDisabledValidationSplit(t *testing.T) {
	gepa := &GEPA{
		config: DefaultGEPAConfig(),
		state:  NewGEPAState(),
	}

	dataset := newCountingDataset([]core.Example{
		{Outputs: map[string]any{"output": "one"}},
		{Outputs: map[string]any{"output": "two"}},
	})

	trainDataset, validationExamples, err := gepa.prepareOptimizationDatasets(dataset)
	require.NoError(t, err)
	assert.Same(t, dataset, trainDataset)
	assert.Nil(t, validationExamples)
}

func TestPrepareOptimizationDatasetsUsesExplicitValidationExamples(t *testing.T) {
	gepa := &GEPA{
		config: DefaultGEPAConfig(),
		state:  NewGEPAState(),
	}
	gepa.config.ValidationSplit = 0.5
	gepa.config.ValidationExamples = []core.Example{
		{Outputs: map[string]any{"output": "val-a"}},
		{Outputs: map[string]any{"output": "val-b"}},
	}

	dataset := newCountingDataset([]core.Example{
		{Outputs: map[string]any{"output": "train-a"}},
		{Outputs: map[string]any{"output": "train-b"}},
	})

	trainDataset, validationExamples, err := gepa.prepareOptimizationDatasets(dataset)
	require.NoError(t, err)

	trainExamples := core.DatasetToSlice(trainDataset)
	require.Len(t, trainExamples, 2)
	require.Len(t, validationExamples, 2)
	assert.Equal(t, "train-a", trainExamples[0].Outputs["output"])
	assert.Equal(t, "train-b", trainExamples[1].Outputs["output"])
	assert.Equal(t, "val-a", validationExamples[0].Outputs["output"])
	assert.Equal(t, "val-b", validationExamples[1].Outputs["output"])
}

func TestPrepareOptimizationDatasetsBoundarySizes(t *testing.T) {
	tests := []struct {
		name             string
		examples         []core.Example
		validationSplit  float64
		expectedTrainLen int
		expectedValLen   int
	}{
		{
			name:             "single example stays in train",
			examples:         []core.Example{{Outputs: map[string]any{"output": "one"}}},
			validationSplit:  0.5,
			expectedTrainLen: 1,
			expectedValLen:   0,
		},
		{
			name: "two examples split one and one",
			examples: []core.Example{
				{Outputs: map[string]any{"output": "one"}},
				{Outputs: map[string]any{"output": "two"}},
			},
			validationSplit:  0.5,
			expectedTrainLen: 1,
			expectedValLen:   1,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			gepa := &GEPA{
				config: DefaultGEPAConfig(),
				state:  NewGEPAState(),
				rng:    rand.New(rand.NewSource(1)),
			}
			gepa.config.ValidationSplit = tt.validationSplit

			trainDataset, validationExamples, err := gepa.prepareOptimizationDatasets(newCountingDataset(tt.examples))
			require.NoError(t, err)

			trainExamples := core.DatasetToSlice(trainDataset)
			assert.Len(t, trainExamples, tt.expectedTrainLen)
			assert.Len(t, validationExamples, tt.expectedValLen)

			seen := make(map[string]int)
			for _, example := range trainExamples {
				seen[example.Outputs["output"].(string)]++
			}
			for _, example := range validationExamples {
				seen[example.Outputs["output"].(string)]++
			}
			assert.Len(t, seen, len(tt.examples))
		})
	}
}

func TestEvaluateCandidateWithAdapterUsesWholeProgramComponentTexts(t *testing.T) {
	gepa := &GEPA{
		config: DefaultGEPAConfig(),
		state:  NewGEPAState(),
	}

	examples := []core.Example{
		{Outputs: map[string]any{"output": "alpha tuned|beta tuned"}},
	}
	adapter := newGEPAScorerAdapter(newTwoModuleCandidateEvaluationTestProgram("alpha base", "beta base"), examples, core.MetricScorer(exactOutputMetric), false)

	candidate := &GEPACandidate{
		ID:          "whole-program-candidate",
		ModuleName:  "alpha",
		Instruction: "alpha tuned",
		ComponentTexts: map[string]string{
			"alpha": "alpha tuned",
			"beta":  "beta tuned",
		},
	}

	evaluation := gepa.evaluateCandidateWithAdapter(context.Background(), candidate, adapter)
	require.NotNil(t, evaluation)
	assert.Equal(t, 1.0, evaluation.TotalScore)
	assert.Equal(t, 1.0, evaluation.AverageScore)
	require.Len(t, evaluation.Cases, 1)
	assert.Equal(t, "alpha tuned|beta tuned", evaluation.Cases[0].Outputs["output"])
}

func TestBuildValidationFrontierTracksCoverage(t *testing.T) {
	evaluations := map[string]*gepaCandidateEvaluation{
		"candidate-a": {
			Cases: []gepaEvaluationCase{
				{Example: core.Example{Outputs: map[string]any{"output": "a-0"}}, Score: 1.0},
				{Example: core.Example{Outputs: map[string]any{"output": "a-1"}}, Score: 0.0},
				{Example: core.Example{Outputs: map[string]any{"output": "a-2"}}, Score: 0.0},
			},
			AverageScore: 1.0 / 3.0,
		},
		"candidate-b": {
			Cases: []gepaEvaluationCase{
				{Example: core.Example{Outputs: map[string]any{"output": "b-0"}}, Score: 1.0},
				{Example: core.Example{Outputs: map[string]any{"output": "b-1"}}, Score: 1.0},
				{Example: core.Example{Outputs: map[string]any{"output": "b-2"}}, Score: 0.0},
			},
			AverageScore: 2.0 / 3.0,
		},
		"candidate-c": {
			Cases: []gepaEvaluationCase{
				{Example: core.Example{Outputs: map[string]any{"output": "c-0"}}, Score: 0.0},
				{Example: core.Example{Outputs: map[string]any{"output": "c-1"}}, Score: 1.0},
				{Example: core.Example{Outputs: map[string]any{"output": "c-2"}}, Score: 1.0},
			},
			AverageScore: 2.0 / 3.0,
		},
	}

	frontier, coverage := buildValidationFrontier(evaluations)
	require.Len(t, frontier, 3)
	assert.Equal(t, []string{"candidate-b"}, frontier[0].CandidateIDs)
	assert.Equal(t, []string{"candidate-b", "candidate-c"}, frontier[1].CandidateIDs)
	assert.Equal(t, []string{"candidate-c"}, frontier[2].CandidateIDs)
	assert.Equal(t, 2, coverage["candidate-b"])
	assert.Equal(t, 2, coverage["candidate-c"])
	assert.NotContains(t, coverage, "candidate-a")
}

func TestBuildValidationFrontierPrunesDominatedTiedWinners(t *testing.T) {
	evaluations := map[string]*gepaCandidateEvaluation{
		"candidate-a": {
			Cases: []gepaEvaluationCase{
				{Example: core.Example{Outputs: map[string]any{"output": "a-0"}}, Score: 1.0},
				{Example: core.Example{Outputs: map[string]any{"output": "a-1"}}, Score: 0.0},
			},
			AverageScore: 0.5,
		},
		"candidate-b": {
			Cases: []gepaEvaluationCase{
				{Example: core.Example{Outputs: map[string]any{"output": "b-0"}}, Score: 1.0},
				{Example: core.Example{Outputs: map[string]any{"output": "b-1"}}, Score: 1.0},
			},
			AverageScore: 1.0,
		},
		"candidate-c": {
			Cases: []gepaEvaluationCase{
				{Example: core.Example{Outputs: map[string]any{"output": "c-0"}}, Score: 0.0},
				{Example: core.Example{Outputs: map[string]any{"output": "c-1"}}, Score: 1.0},
			},
			AverageScore: 0.5,
		},
	}

	frontier, coverage := buildValidationFrontier(evaluations)
	require.Len(t, frontier, 2)
	assert.Equal(t, []string{"candidate-b"}, frontier[0].CandidateIDs)
	assert.Equal(t, []string{"candidate-b"}, frontier[1].CandidateIDs)
	assert.Equal(t, 2, coverage["candidate-b"])
	assert.NotContains(t, coverage, "candidate-a")
	assert.NotContains(t, coverage, "candidate-c")
}

func TestMetricSelectionPopulationUsesFrontierCoverage(t *testing.T) {
	gepa := &GEPA{
		config: DefaultGEPAConfig(),
		state:  NewGEPAState(),
		rng:    rand.New(rand.NewSource(2)),
	}

	population := &Population{
		Candidates: []*GEPACandidate{
			{ID: "candidate-a", Fitness: 0.9},
			{ID: "candidate-b", Fitness: 0.4},
		},
	}
	gepa.state.SetCandidateValidationEvaluations(map[string]*gepaCandidateEvaluation{
		"candidate-a": {AverageScore: 0.4, Cases: []gepaEvaluationCase{{Score: 0.6}, {Score: 0.6}, {Score: 0}}},
		"candidate-b": {AverageScore: 0.3, Cases: []gepaEvaluationCase{{Score: 0}, {Score: 0}, {Score: 0.9}}},
	})

	validationPopulation, ok := gepa.metricSelectionPopulation(population, true)
	require.True(t, ok)
	require.Len(t, validationPopulation.Candidates, 2)
	assert.InDelta(t, 2.0/3.0, validationPopulation.Candidates[0].Fitness, 1e-9)
	assert.InDelta(t, 1.0/3.0, validationPopulation.Candidates[1].Fitness, 1e-9)
	assert.Equal(t, 0.9, population.Candidates[0].Fitness)
	assert.Equal(t, 0.4, population.Candidates[1].Fitness)
}

func TestSelectCandidateForUpdatePrefersValidationFrontierContributor(t *testing.T) {
	gepa := &GEPA{
		config: &GEPAConfig{
			SelectionStrategy: "roulette",
		},
		state: NewGEPAState(),
		rng:   rand.New(rand.NewSource(2)),
	}

	population := &Population{
		Candidates: []*GEPACandidate{
			{ID: "candidate-a", Fitness: 0.1},
			{ID: "candidate-b", Fitness: 0.9},
		},
	}
	gepa.state.SetCandidateValidationEvaluations(map[string]*gepaCandidateEvaluation{
		"candidate-a": {AverageScore: 0.4, Cases: []gepaEvaluationCase{{Score: 0.4}}},
		"candidate-b": {AverageScore: 0.3, Cases: []gepaEvaluationCase{{Score: 0.3}}},
	})

	selected := gepa.selectCandidateForUpdate(population)
	require.NotNil(t, selected)
	assert.Equal(t, "candidate-a", selected.ID)
}

func TestSelectCandidateForUpdateFallsBackWhenValidationCoverageIsPartial(t *testing.T) {
	gepa := &GEPA{
		config: &GEPAConfig{
			SelectionStrategy: "roulette",
		},
		state: NewGEPAState(),
		rng:   rand.New(rand.NewSource(2)),
	}

	population := &Population{
		Candidates: []*GEPACandidate{
			{ID: "candidate-a", Fitness: 1.0},
			{ID: "candidate-b", Fitness: 0.0},
		},
	}
	gepa.state.SetCandidateValidationEvaluations(map[string]*gepaCandidateEvaluation{
		"candidate-b": {AverageScore: 1.0},
	})

	selected := gepa.selectCandidateForUpdate(population)
	require.NotNil(t, selected)
	assert.Equal(t, "candidate-a", selected.ID)
}

func TestCompileMaterializesDatasetOnceForIterativeLoop(t *testing.T) {
	mockLLM := &testutil.MockLLM{}
	setupGEPAMockLLM(mockLLM)
	core.SetDefaultLLM(mockLLM)

	config := DefaultGEPAConfig()
	config.MaxGenerations = 3
	config.MutationRate = 0.0
	config.EvaluationBatchSize = 2

	gepa, err := NewGEPA(config)
	require.NoError(t, err)

	dataset := newCountingDataset([]core.Example{
		{Outputs: map[string]any{"output": "alpha base"}},
		{Outputs: map[string]any{"output": "alpha base"}},
	})

	_, err = gepa.Compile(context.Background(), newCandidateEvaluationTestProgram("alpha base"), dataset, exactOutputMetric)
	require.NoError(t, err)

	resetCalls, nextCalls := dataset.counts()
	assert.Equal(t, 1, resetCalls)
	assert.Equal(t, 3, nextCalls, "materialization must read through EOF, not just the first batch")
}

func TestGEPACompileEpochBatches(t *testing.T) {
	examples := make([]core.Example, 5)
	for i := range examples {
		examples[i] = core.Example{Outputs: map[string]any{"index": i, "output": "alpha base"}}
	}
	for _, batchSize := range []int{1, 2, 9} {
		t.Run(fmt.Sprint(batchSize), func(t *testing.T) {
			batchesPerEpoch := (len(examples) + batchSize - 1) / batchSize
			run := func(runDir string, stopGeneration int) [][]int {
				llm := &compatSingleInstructionLLM{proposal: "unused instruction"}
				config := DefaultGEPAConfig()
				config.GenerationLLM, config.ReflectionLLM = llm, llm
				config.MaxGenerations = 2*batchesPerEpoch + 2
				config.SkipPerfectScore = false
				config.MutationRate = 0
				config.EvaluationBatchSize = batchSize
				config.RandomSeed = 43
				config.RunDir = runDir
				var batches [][]int
				config.StopCallbacks = []GEPAStopper{func(_ context.Context, optimizer *GEPA) *GEPAStopDecision {
					state := optimizer.GetOptimizationState()
					candidate := optimizer.CurrentPopulation().Candidates[0]
					evaluation := state.GetCandidateEvaluation(candidate.ID)
					if evaluation == nil {
						return nil
					}
					var indexes []int
					for _, evalCase := range evaluation.Cases {
						indexes = append(indexes, evalCase.Example.Outputs["index"].(int))
					}
					batches = append(batches, indexes)
					if state.CurrentGeneration == stopGeneration {
						return &GEPAStopDecision{Reason: "test_pause"}
					}
					return nil
				}}
				optimizer, err := NewGEPA(config)
				require.NoError(t, err)
				_, err = optimizer.Compile(context.Background(), newCandidateEvaluationTestProgram("alpha base"), datasets.NewSimpleDataset(examples), exactOutputMetric)
				require.NoError(t, err)
				return batches
			}
			batches := run("", -1)
			require.Len(t, batches, 2*batchesPerEpoch)
			for epoch := range 2 {
				var visited []int
				for _, batch := range batches[epoch*batchesPerEpoch : (epoch+1)*batchesPerEpoch] {
					require.NotEmpty(t, batch)
					require.LessOrEqual(t, len(batch), batchSize)
					visited = append(visited, batch...)
				}
				assert.ElementsMatch(t, []int{0, 1, 2, 3, 4}, visited, "each epoch visits every example exactly once")
			}
			assert.NotEqual(t, batches[:batchesPerEpoch], batches[batchesPerEpoch:], "reshuffle between epochs")
			assert.Equal(t, batches, run("", -1), "seeded replay")
			runDir := t.TempDir()
			stopped := run(runDir, 1)
			resumed := run(runDir, -1)
			assert.Equal(t, batches, append(stopped, resumed...), "resume reconstructs the same epoch position")
		})
	}
}

func TestGEPACompileUsesFullTrainingSetForFinalSelection(t *testing.T) {
	llm := &compatSingleInstructionLLM{proposal: "alpha tuned"}
	config := DefaultGEPAConfig()
	config.GenerationLLM, config.ReflectionLLM = llm, llm
	config.MaxGenerations = 1
	config.EvaluationBatchSize = 1
	config.RandomSeed = 1
	optimizer, err := NewGEPA(config)
	require.NoError(t, err)
	// A specialist wins the old fixed first example, but the seed wins overall.
	examples := []core.Example{
		{Outputs: map[string]any{"output": "alpha tuned"}},
		{Outputs: map[string]any{"output": "alpha base"}},
		{Outputs: map[string]any{"output": "alpha base"}},
	}
	result, err := optimizer.Compile(context.Background(), newCandidateEvaluationTestProgram("alpha base"), datasets.NewSimpleDataset(examples), exactOutputMetric)
	require.NoError(t, err)
	assert.Equal(t, "alpha base", result.Modules["alpha"].GetSignature().Instruction)
	_, score, _ := optimizer.GetOptimizationState().BestCandidateForApplication()
	assert.InDelta(t, 2.0/3.0, score, 1e-9)
}

func TestCompileResumesFromSavedRunState(t *testing.T) {
	mockLLM := &testutil.MockLLM{}
	setupGEPAMockLLM(mockLLM)
	core.SetDefaultLLM(mockLLM)

	runDir := t.TempDir()
	config := DefaultGEPAConfig()
	config.RunDir = runDir
	config.MaxGenerations = 3
	config.MutationRate = 0.0
	config.EvaluationBatchSize = 1
	config.StopCallbacks = []GEPAStopper{
		func(ctx context.Context, gepa *GEPA) *GEPAStopDecision {
			if gepa.state.CurrentGeneration > 0 {
				return nil
			}
			if gepa.state.MetricCallCount() == 0 {
				return nil
			}
			return &GEPAStopDecision{Reason: "unit_test_resume_stop"}
		},
	}

	firstRun, err := NewGEPA(config)
	require.NoError(t, err)

	dataset := newCountingDataset([]core.Example{
		{Outputs: map[string]any{"output": "alpha base"}},
	})
	_, err = firstRun.Compile(context.Background(), newCandidateEvaluationTestProgram("alpha base"), dataset, exactOutputMetric)
	require.NoError(t, err)
	assert.Equal(t, "unit_test_resume_stop", firstRun.state.StopReason)
	assert.Equal(t, 0, firstRun.state.CurrentGeneration)
	assert.FileExists(t, filepath.Join(runDir, "gepa_state.json"))

	resumeConfig := DefaultGEPAConfig()
	resumeConfig.RunDir = runDir
	resumeConfig.MaxGenerations = 3
	resumeConfig.SkipPerfectScore = false
	resumeConfig.MutationRate = 0.0
	resumeConfig.EvaluationBatchSize = 1

	secondRun, err := NewGEPA(resumeConfig)
	require.NoError(t, err)

	_, err = secondRun.Compile(context.Background(), newCandidateEvaluationTestProgram("alpha base"), dataset, exactOutputMetric)
	require.NoError(t, err)
	assert.Equal(t, 2, secondRun.state.CurrentGeneration)
	assert.Greater(t, secondRun.state.MetricCallCount(), 1)
	assert.NotEqual(t, "unit_test_resume_stop", secondRun.state.StopReason)
}

func TestCompileStopsWhenMetricBudgetReached(t *testing.T) {
	mockLLM := &testutil.MockLLM{}
	setupGEPAMockLLM(mockLLM)
	core.SetDefaultLLM(mockLLM)

	config := DefaultGEPAConfig()
	config.MaxGenerations = 5
	config.MutationRate = 0.0
	config.EvaluationBatchSize = 2
	config.MaxMetricCalls = 2

	gepa, err := NewGEPA(config)
	require.NoError(t, err)

	dataset := newCountingDataset([]core.Example{
		{Inputs: map[string]any{"index": 0}, Outputs: map[string]any{"output": "alpha base"}},
		{Inputs: map[string]any{"index": 1}, Outputs: map[string]any{"output": "alpha base"}},
	})

	_, err = gepa.Compile(context.Background(), newCandidateEvaluationTestProgram("alpha base"), dataset, exactOutputMetric)
	require.NoError(t, err)

	assert.Equal(t, 2, gepa.state.MetricCallCount())
	assert.Equal(t, gepaStopReasonMetricBudget, gepa.state.StopReason)
	assert.Equal(t, 0, gepa.state.CurrentGeneration)
}

func TestCompileStopsWhenScoreThresholdReached(t *testing.T) {
	mockLLM := &testutil.MockLLM{}
	setupGEPAMockLLM(mockLLM)
	core.SetDefaultLLM(mockLLM)

	config := DefaultGEPAConfig()
	config.MaxGenerations = 5
	config.MutationRate = 0.0
	config.EvaluationBatchSize = 1
	config.ScoreThreshold = 1.0

	gepa, err := NewGEPA(config)
	require.NoError(t, err)

	dataset := newCountingDataset([]core.Example{
		{Outputs: map[string]any{"output": "alpha base"}},
	})

	_, err = gepa.Compile(context.Background(), newCandidateEvaluationTestProgram("alpha base"), dataset, exactOutputMetric)
	require.NoError(t, err)

	assert.Equal(t, gepaStopReasonScoreThreshold, gepa.state.StopReason)
	assert.Equal(t, 0, gepa.state.CurrentGeneration)
	require.NotNil(t, gepa.state.StopMetadata)
	assert.Equal(t, gepaStopScoreSourceValidation, gepa.state.StopMetadata["score_source"])
}

func TestCompileStopsWithCustomStopper(t *testing.T) {
	mockLLM := &testutil.MockLLM{}
	setupGEPAMockLLM(mockLLM)
	core.SetDefaultLLM(mockLLM)

	config := DefaultGEPAConfig()
	config.MaxGenerations = 5
	config.MutationRate = 0.0
	config.EvaluationBatchSize = 1
	config.StopCallbacks = []GEPAStopper{
		func(ctx context.Context, gepa *GEPA) *GEPAStopDecision {
			if gepa.state.MetricCallCount() == 0 {
				return nil
			}
			return &GEPAStopDecision{
				Reason: "unit_test_stop",
				Metadata: map[string]any{
					"metric_calls": gepa.state.MetricCallCount(),
				},
			}
		},
	}

	gepa, err := NewGEPA(config)
	require.NoError(t, err)

	dataset := newCountingDataset([]core.Example{
		{Outputs: map[string]any{"output": "alpha base"}},
	})

	_, err = gepa.Compile(context.Background(), newCandidateEvaluationTestProgram("alpha base"), dataset, exactOutputMetric)
	require.NoError(t, err)

	assert.Equal(t, "unit_test_stop", gepa.state.StopReason)
	require.NotNil(t, gepa.state.StopMetadata)
	assert.Equal(t, 1, gepa.state.StopMetadata["metric_calls"])
}

func TestEvaluateStopDecisionHonorsMaxRuntime(t *testing.T) {
	gepa := &GEPA{
		config: DefaultGEPAConfig(),
		state:  NewGEPAState(),
	}
	gepa.config.MaxRuntime = 10 * time.Millisecond
	gepa.state.StartTime = time.Now().Add(-20 * time.Millisecond)

	decision := gepa.evaluateStopDecision(context.Background())
	require.NotNil(t, decision)
	assert.Equal(t, gepaStopReasonMaxRuntime, decision.Reason)
}

func TestEvolutionaryOperators(t *testing.T) {
	// Set up mock LLM
	mockLLM := &testutil.MockLLM{}
	setupGEPAMockLLM(mockLLM)
	core.SetDefaultLLM(mockLLM)

	config := &GEPAConfig{
		TournamentSize: 2,
		MutationRate:   1.0, // Always apply mutation for testing
	}

	gepa, err := NewGEPA(config)
	require.NoError(t, err)

	// Create test candidates
	candidates := []*GEPACandidate{
		{
			ID:          "candidate1",
			ModuleName:  "test",
			Instruction: "First instruction",
			Fitness:     0.8,
			Generation:  0,
		},
		{
			ID:          "candidate2",
			ModuleName:  "test",
			Instruction: "Second instruction",
			Fitness:     0.6,
			Generation:  0,
		},
		{
			ID:          "candidate3",
			ModuleName:  "test",
			Instruction: "Third instruction",
			Fitness:     0.4,
			Generation:  0,
		},
		{
			ID:          "candidate4",
			ModuleName:  "test",
			Instruction: "Fourth instruction",
			Fitness:     0.2,
			Generation:  0,
		},
	}

	population := &Population{
		Candidates:    candidates,
		Generation:    0,
		BestFitness:   0.8,
		BestCandidate: candidates[0],
	}

	// Test tournament selection
	selected := gepa.tournamentSelection(population, 2)
	assert.Len(t, selected, 2)
}

func TestGEPACompileBasic(t *testing.T) {
	// Set up mock LLM
	mockLLM := &testutil.MockLLM{}
	setupGEPAMockLLM(mockLLM)
	core.SetDefaultLLM(mockLLM)

	config := &GEPAConfig{
		MaxGenerations:      2,
		EvaluationBatchSize: 2,
		ConcurrencyLevel:    2, // Set a positive concurrency level
	}

	gepa, err := NewGEPA(config)
	require.NoError(t, err)

	program := core.NewProgramFromModule("test_module", newStaticCandidateTestModule("Process the input."))

	// Create test dataset
	dataset := testutil.NewMockDataset([]core.Example{
		{
			Inputs:  map[string]any{"input": "test input 1"},
			Outputs: map[string]any{"output": "expected output 1"},
		},
		{
			Inputs:  map[string]any{"input": "test input 2"},
			Outputs: map[string]any{"output": "expected output 2"},
		},
		{
			Inputs:  map[string]any{"input": "test input 3"},
			Outputs: map[string]any{"output": "expected output 3"},
		},
	})

	// Run optimization
	optimizedProgram, err := gepa.Compile(context.Background(), program, dataset, mockMetric)
	require.NoError(t, err)
	require.NotNil(t, optimizedProgram)

	// Verify optimization state
	state := gepa.GetOptimizationState()
	assert.GreaterOrEqual(t, state.CurrentGeneration, 0) // Changed to >= 0 since convergence can happen at generation 0
	assert.NotNil(t, state.BestCandidate)
	assert.GreaterOrEqual(t, state.BestFitness, 0.0)

	// Verify population history
	assert.NotEmpty(t, state.PopulationHistory)
	assert.GreaterOrEqual(t, len(state.PopulationHistory), 1)
}

func TestConvergenceDetection(t *testing.T) {
	// Set up mock LLM
	mockLLM := &testutil.MockLLM{}
	setupGEPAMockLLM(mockLLM)
	core.SetDefaultLLM(mockLLM)

	config := &GEPAConfig{
		ConvergenceThreshold: 0.01,
		StagnationLimit:      2,
	}

	gepa, err := NewGEPA(config)
	require.NoError(t, err)

	// Test initial state (should not be converged)
	assert.False(t, gepa.hasConverged())

	// Simulate unsuccessful proposals; elapsed time is controlled by MaxRuntime.
	gepa.state.ConvergenceStatus.StagnationCount = config.StagnationLimit

	// Should now be converged due to stagnation
	assert.True(t, gepa.hasConverged())
}

func TestAdvancedSelectionStrategies(t *testing.T) {
	// Set up mock LLM
	mockLLM := &testutil.MockLLM{}
	setupGEPAMockLLM(mockLLM)
	core.SetDefaultLLM(mockLLM)

	gepa, err := NewGEPA(DefaultGEPAConfig())
	require.NoError(t, err)

	candidates := []*GEPACandidate{
		{ID: "sel-1", Fitness: 0.9},
		{ID: "sel-2", Fitness: 0.7},
		{ID: "sel-3", Fitness: 0.5},
		{ID: "sel-4", Fitness: 0.3},
	}

	population := &Population{
		Candidates: candidates,
	}

	// Test roulette selection
	selected := gepa.rouletteSelection(population, 2)
	assert.Len(t, selected, 2)
}

func TestBuildReflectionInputBoundsWorstCases(t *testing.T) {
	gepa := &GEPA{
		config: DefaultGEPAConfig(),
		state:  NewGEPAState(),
	}

	cases := make([]gepaEvaluationCase, 0, 5)
	for i := 0; i < 5; i++ {
		cases = append(cases, gepaEvaluationCase{
			Example: core.Example{
				Inputs:  map[string]any{"question": fmt.Sprintf("q-%d", i)},
				Outputs: map[string]any{"output": fmt.Sprintf("expected-%d", i)},
			},
			Outputs: map[string]any{"output": fmt.Sprintf("actual-%d", i)},
			Score:   float64(i) / 10.0,
		})
	}

	// A failed call takes priority over a completed case with the same score.
	cases[3].Err = assert.AnError
	cases[3].Score = 0
	reflectionInput := gepa.buildReflectionInput(&gepaCandidateEvaluation{
		Cases:        cases,
		AverageScore: 0.14,
	})
	require.NotNil(t, reflectionInput)
	assert.Len(t, reflectionInput.WorstCases, maxReflectionWorstCases)
	assert.Len(t, reflectionInput.BestCases, maxReflectionBestCases)
	assert.Equal(t, `{"question":"q-3"}`, reflectionInput.WorstCases[0].InputSummary)
	assert.Equal(t, `{"question":"q-0"}`, reflectionInput.WorstCases[1].InputSummary)
	assert.Equal(t, `{"question":"q-4"}`, reflectionInput.BestCases[0].InputSummary)
}

func TestErrorHandlingAndEdgeCases(t *testing.T) {
	// Set up mock LLM
	mockLLM := &testutil.MockLLM{}
	setupGEPAMockLLM(mockLLM)
	core.SetDefaultLLM(mockLLM)

	config := DefaultGEPAConfig()

	gepa, err := NewGEPA(config)
	require.NoError(t, err)

	// Test with empty population
	emptyPopulation := &Population{
		Candidates: []*GEPACandidate{},
	}

	// Test selection with empty population - should not panic
	selected := gepa.tournamentSelection(emptyPopulation, 0)
	assert.Empty(t, selected)

	// Test candidate copying
	original := &GEPACandidate{
		ID:          "copy-test",
		ModuleName:  "copy-module",
		Instruction: "Original instruction",
		ComponentTexts: map[string]string{
			"copy-module": "Original instruction",
		},
		Fitness:  0.8,
		Metadata: map[string]any{"key": "value"},
	}

	copied := gepa.copyCandidate(original)
	assert.Equal(t, original.Instruction, copied.Instruction)
	assert.Equal(t, original.Fitness, copied.Fitness)
	assert.Equal(t, original.ID, copied.ID) // copyCandidate preserves original ID
	assert.NotSame(t, original, copied)     // But creates a new instance
	assert.Equal(t, original.ComponentTexts, copied.ComponentTexts)

	// Test convergence with various states
	gepa.state.BestFitness = 1.0
	gepa.state.ConvergenceStatus.StagnationCount = 0
	assert.False(t, gepa.hasConverged()) // High fitness but no stagnation
}

func TestFindClosestCommonAncestorPrefersNearestSharedAncestor(t *testing.T) {
	gepa := &GEPA{state: NewGEPAState()}

	root := &GEPACandidate{
		ID:             "root",
		ComponentTexts: map[string]string{"alpha": "alpha base", "beta": "beta base"},
	}
	ancestor := &GEPACandidate{
		ID:             "ancestor",
		ComponentTexts: map[string]string{"alpha": "alpha base", "beta": "beta base"},
		ParentIDs:      []string{"root"},
	}
	left := &GEPACandidate{
		ID:             "left",
		ComponentTexts: map[string]string{"alpha": "alpha tuned", "beta": "beta base"},
		ParentIDs:      []string{"ancestor"},
	}
	right := &GEPACandidate{
		ID:             "right",
		ComponentTexts: map[string]string{"alpha": "alpha base", "beta": "beta tuned"},
		ParentIDs:      []string{"ancestor"},
	}

	gepa.state.PopulationHistory = []*Population{
		{Generation: 0, Candidates: []*GEPACandidate{root, ancestor}},
		{Generation: 1, Candidates: []*GEPACandidate{left, right}},
	}

	commonAncestor := gepa.findClosestCommonAncestor(left, right)
	require.NotNil(t, commonAncestor)
	assert.Equal(t, "ancestor", commonAncestor.ID)
}

func TestBuildAncestorMergedCandidateAdoptsPartnerOnlyComponents(t *testing.T) {
	gepa := &GEPA{
		state: NewGEPAState(),
		rng:   rand.New(rand.NewSource(7)),
	}

	source := &GEPACandidate{
		ID:          "source",
		ModuleName:  "alpha",
		Instruction: "alpha tuned",
		ComponentTexts: map[string]string{
			"alpha": "alpha tuned",
			"beta":  "beta base",
		},
		Fitness: 0.4,
	}
	partner := &GEPACandidate{
		ID:          "partner",
		ModuleName:  "beta",
		Instruction: "beta tuned",
		ComponentTexts: map[string]string{
			"alpha": "alpha base",
			"beta":  "beta tuned",
		},
	}
	ancestor := &GEPACandidate{
		ID: "ancestor",
		ComponentTexts: map[string]string{
			"alpha": "alpha base",
			"beta":  "beta base",
		},
	}

	merged := gepa.buildAncestorMergedCandidate(source, &gepaAncestorMergeChoice{
		partner:           partner,
		ancestor:          ancestor,
		adoptedComponents: []string{"beta"},
		coverage:          1,
	}, 3)
	require.NotNil(t, merged)

	assert.Equal(t, 3, merged.Generation)
	assert.Equal(t, "beta", merged.ModuleName)
	assert.Equal(t, "beta tuned", merged.Instruction)
	assert.Equal(t, map[string]string{
		"alpha": "alpha tuned",
		"beta":  "beta tuned",
	}, merged.ComponentTexts)
	assert.Equal(t, []string{"source", "partner"}, merged.ParentIDs)
	assert.Equal(t, "ancestor_merge", merged.Metadata["proposal_type"])
	assert.Equal(t, "partner", merged.Metadata["merge_partner_id"])
	assert.Equal(t, "ancestor", merged.Metadata["merge_common_ancestor_id"])
	assert.Equal(t, buildAncestorMergeAttemptKey("source", "partner", "ancestor", []string{"beta"}), merged.Metadata["merge_attempt_key"])
}

func TestSetProgressReporter(t *testing.T) {
	// Set up mock LLM
	mockLLM := &testutil.MockLLM{}
	setupGEPAMockLLM(mockLLM)
	core.SetDefaultLLM(mockLLM)

	gepa, err := NewGEPA(DefaultGEPAConfig())
	require.NoError(t, err)

	// Test setting progress reporter
	mockReporter := &MockProgressReporter{}
	gepa.SetProgressReporter(mockReporter)

	// Verify it was set (no direct getter, but this tests the function)
	assert.NotNil(t, gepa.progressReporter)
}

// MockProgressReporter for testing.
type MockProgressReporter struct{}

func (m *MockProgressReporter) Report(operation string, current, total int) {
	// Mock implementation
}

func TestEvaluateCandidateWithAdapterRunsExamplesConcurrently(t *testing.T) {
	for _, level := range []int{1, 3} {
		t.Run(fmt.Sprintf("level_%d", level), func(t *testing.T) {
			gepa := &GEPA{config: DefaultGEPAConfig(), state: NewGEPAState()}
			gepa.config.ConcurrencyLevel = level

			var mu sync.Mutex
			inFlight, peak := 0, 0
			full := make(chan struct{})
			program := core.NewProgramWithForwardFactory(map[string]core.Module{
				"alpha": newStaticCandidateTestModule("alpha"),
			}, func(map[string]core.Module) func(context.Context, map[string]any) (map[string]any, error) {
				return func(ctx context.Context, inputs map[string]any) (map[string]any, error) {
					mu.Lock()
					inFlight++
					if inFlight > peak {
						peak = inFlight
					}
					if inFlight == level && peak == level {
						select {
						case <-full:
						default:
							close(full)
						}
					}
					mu.Unlock()
					// Hold every call until the configured number overlap.
					select {
					case <-full:
					case <-time.After(5 * time.Second):
					}
					GetGEPAState(ctx).AddTraceContext(ctx, &ExecutionTrace{
						CandidateID: CurrentCandidateID(ctx), ModuleName: "alpha", Inputs: inputs, Success: true,
					})
					mu.Lock()
					inFlight--
					mu.Unlock()
					return map[string]any{"output": inputs["q"]}, nil
				}
			})
			var examples []core.Example
			for i := range 7 {
				q := fmt.Sprintf("question-%d", i)
				examples = append(examples, core.Example{Inputs: map[string]any{"q": q}, Outputs: map[string]any{"output": q}})
			}
			adapter := newGEPAScorerAdapter(program, examples, core.MetricScorer(exactOutputMetric), false)
			candidate := &GEPACandidate{ID: "candidate", ModuleName: "alpha", Instruction: "alpha"}

			evaluation := gepa.evaluateCandidateWithAdapter(gepa.withGEPAState(context.Background()), candidate, adapter)

			assert.Equal(t, level, peak, "ConcurrencyLevel must bound and reach the number of in-flight examples")
			assert.Equal(t, 1.0, evaluation.AverageScore)
			assert.Equal(t, len(examples), gepa.state.MetricCallCount())
			require.Len(t, evaluation.Cases, len(examples))
			for i, evalCase := range evaluation.Cases {
				q := examples[i].Inputs["q"].(string)
				assert.Equal(t, q, evalCase.Outputs["output"], "cases keep batch order")
				require.Len(t, evalCase.TraceEvidence, 1, "each example keeps only its own traces")
				assert.Contains(t, evalCase.TraceEvidence[0], q)
			}
		})
	}
}
