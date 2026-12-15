package optimizers

import (
	"context"
	"fmt"
	"math"
	"testing"
	"time"

	"github.com/XiaoConstantine/dspy-go/internal/testutil"
	"github.com/XiaoConstantine/dspy-go/pkg/core"
	"github.com/XiaoConstantine/dspy-go/pkg/errors"
	"github.com/XiaoConstantine/dspy-go/pkg/modules"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/mock"
	"github.com/stretchr/testify/require"
)

type instructionModule struct {
	core.BaseModule
}

func newInstructionModule(name, instruction string) *instructionModule {
	return &instructionModule{
		Signature: core.NewSignature(
			[]core.InputField{{Name: "input"}},
			[]core.OutputField{{Name: "output"}},
		).WithInstruction(instruction),
		DisplayName: name,
		ModuleType:  "test",
	}
}

func (m *instructionModule) Process(ctx context.Context, inputs map[string]any, opts ...core.Option) (map[string]any, error) {
	return map[string]any{"output": "ok", "instruction": m.GetSignature().Instruction}, nil
}

func (m *instructionModule) Clone() core.Module {
	return &instructionModule{
		Signature:   m.Signature,
		LLM:         m.LLM,
		DisplayName: m.DisplayName,
		ModuleType:  m.ModuleType,
	}
}

type selfCloningModule struct{ *instructionModule }

func (m *selfCloningModule) Clone() core.Module { return m }

func TestMIPRORejectsProgramsWithoutPredictors(t *testing.T) {
	leaf := &selfCloningModule{newInstructionModule("task", "original")}
	program := core.NewProgramFromModule("pipeline", core.NewModuleChain(leaf))
	model := new(testutil.MockLLM)
	model.On("Generate", mock.Anything, mock.Anything, mock.Anything).Return(&core.LLMResponse{Content: "replacement"}, nil)
	strategy := new(MockSearchStrategy)
	strategy.On("Initialize", mock.Anything).Return(nil)
	strategy.On("SuggestParams", mock.Anything).Return(map[string]any{"module_0_instruction": 1.0}, nil)
	strategy.On("UpdateResults", mock.Anything, mock.Anything).Return(nil)
	m := NewMIPRO(nil, WithModels(model, model), WithNumTrials(1), WithNumCandidates(1), WithSearchStrategy(strategy))
	examples := []core.Example{{Inputs: map[string]any{"input": "sample"}}}
	_, err := m.CompileExamples(t.Context(), program, examples, func(_, _ map[string]any) float64 { return 0 })
	assert.Equal(t, "original", leaf.GetSignature().Instruction)
	require.ErrorContains(t, err, "no Predict module")
	model.AssertNotCalled(t, "Generate", mock.Anything, mock.Anything, mock.Anything)
}

func TestMIPROIgnoresDeterministicSteps(t *testing.T) {
	model := new(testutil.MockLLM)
	model.On("Generate", mock.Anything, mock.Anything, mock.Anything).Return(&core.LLMResponse{Content: "replacement"}, nil).Times(4)
	g := InstructionGenerator{PromptModel: model, MaxCandidates: 4}
	helper := &selfCloningModule{newInstructionModule("helper", "original")}
	p := newStaticCandidateTestModule("")
	program := core.NewProgramFromModule("pipeline", core.NewModuleChain(helper, helper, core.NewModuleChain(helper, p)))
	candidates, err := g.GenerateCandidates(t.Context(), program, nil)
	require.NoError(t, err)
	require.Len(t, candidates, 1)
	require.Len(t, candidates[0], 4)
	model.AssertExpectations(t)
}

// TestMIPRO contains all tests for the MIPRO optimizer.
func TestMIPRO(t *testing.T) {
	t.Run("Constructor and Configuration", func(t *testing.T) {
		t.Run("NewMIPRO creates instance with default values", func(t *testing.T) {
			metric := func(example, prediction map[string]any, ctx context.Context) float64 {
				return 1.0
			}

			mipro := NewMIPRO(metric)

			assert.NotNil(t, mipro)
			assert.Equal(t, MediumMode, mipro.config.Mode)
			assert.NotNil(t, mipro.state)
			assert.True(t, math.IsInf(mipro.state.BestScore, -1))
			assert.NotNil(t, mipro.metrics)
		})

		t.Run("Options properly configure MIPRO", func(t *testing.T) {
			metric := func(example, prediction map[string]any, ctx context.Context) float64 {
				return 1.0
			}

			mipro := NewMIPRO(metric,
				WithMode(LightMode),
				WithNumTrials(10),
				WithTeacherSettings(map[string]any{
					"temperature": 0.7,
				}),
			)

			assert.Equal(t, LightMode, mipro.config.Mode)
			assert.Equal(t, 10, mipro.config.NumTrials)
			assert.Equal(t, 0.7, mipro.config.TeacherSettings["temperature"])
		})
	})

	t.Run("Teacher-Student Functionality", func(t *testing.T) {
		t.Run("Teacher generates high-quality demonstrations", func(t *testing.T) {
			ctx := context.Background()
			mockTeacher := new(testutil.MockLLM)
			mockTeacher.On("Generate", mock.Anything, mock.Anything, mock.Anything).Return(
				&core.LLMResponse{Content: "High quality response"}, nil)

			mipro := createTestMIPRO(t)
			mipro.teacherStudent.Teacher = mockTeacher

			example := core.Example{
				Inputs: map[string]any{
					"prompt": "Test prompt",
				},
			}

			result, err := mipro.teacherDemonstration(ctx, example)

			assert.NoError(t, err)
			assert.Equal(t, "High quality response", result.Outputs["completion"])
			mockTeacher.AssertExpectations(t)
		})

		t.Run("Teacher error is properly handled", func(t *testing.T) {
			ctx := context.Background()
			mockTeacher := new(testutil.MockLLM)
			mockTeacher.On("Generate", mock.Anything, mock.Anything, mock.Anything).Return(
				nil, errors.New(errors.LLMGenerationFailed, "teacher error"))

			mipro := createTestMIPRO(t)
			mipro.teacherStudent.Teacher = mockTeacher

			example := core.Example{
				Inputs: map[string]any{
					"prompt": "Test prompt",
				},
			}

			_, err := mipro.teacherDemonstration(ctx, example)

			assert.Error(t, err)
			assert.Contains(t, err.Error(), "teacher error")
		})
	})

	t.Run("Optimization Process", func(t *testing.T) {
		t.Run("Successfully optimizes simple program", func(t *testing.T) {
			ctx := context.Background()

			mockStrategy := new(MockSearchStrategy)
			mockStrategy.On("Initialize", mock.Anything).Return(nil).Once()
			mipro := createTestMIPRO(t)
			mipro.searchStrategy = mockStrategy

			program := createTestProgram()

			// Sample example
			sampleExample := core.Example{
				Inputs:  map[string]any{"prompt": "sample input"},
				Outputs: map[string]any{"completion": "expected output"},
			}

			dataset := testutil.NewMockDataset([]core.Example{sampleExample})

			// Set up instruction generator with a mock LLM
			mockLLM := new(testutil.MockLLM)
			mockLLM.On("Generate", mock.Anything, mock.Anything, mock.Anything).Return(
				&core.LLMResponse{Content: "test instruction"}, nil).Maybe()
			mipro.instructionGenerator.PromptModel = mockLLM

			// Mock dependencies
			mipro.instructionGenerator = &InstructionGenerator{PromptModel: mockLLM}
			mipro.teacherStudent = &TeacherStudentOptimizer{
				Teacher: mockLLM, // Use the same mock LLM
				Student: mockLLM, // Use the same mock LLM
			}

			// Expectations for Compile flow
			mockStrategy.On("SuggestParams", mock.Anything).Return(map[string]any{"module_0_instruction": float64(0)}, nil).Once()

			mockStrategy.On("UpdateResults", mock.Anything, mock.AnythingOfType("float64")).Return(nil).Once()
			dataset.On("Reset").Return()
			dataset.On("Next").Return(sampleExample, true)
			dataset.On("Next").Return(core.Example{}, false)
			// Run the test
			result, err := mipro.Compile(ctx, program, dataset, nil)

			// Verify expectations and call counts
			assert.NoError(t, err)
			assert.NotNil(t, result)
			assert.Equal(t, 0.8, mipro.state.BestScore)
			mockStrategy.AssertExpectations(t)
			dataset.AssertNumberOfCalls(t, "Reset", 1)
			dataset.AssertNumberOfCalls(t, "Next", 2)
		})

		t.Run("Handles optimization failures gracefully", func(t *testing.T) {
			ctx := context.Background()
			mipro := createTestMIPRO(t)

			// Create a failing search strategy
			mockStrategy := new(MockSearchStrategy)
			mockStrategy.On("Initialize", mock.Anything).Return(nil).Once()
			mockStrategy.On("SuggestParams", mock.Anything).Return(
				nil, errors.New(errors.Unknown, "search failed"))
			mipro.searchStrategy = mockStrategy

			program := createTestProgram()
			dataset := createTestDataset()

			// Cast to mock dataset to set expectations
			mockDataset := dataset.(*testutil.MockDataset)

			// Setup expectations for demonstration generation phase
			sampleExample := core.Example{
				Inputs: map[string]any{
					"prompt": "test example", // Include both field names for compatibility
				},
				Outputs: map[string]any{"completion": "expected result"},
			}

			// Expect Next() to be called during demonstration generation
			mockDataset.On("Next").Return(sampleExample, true).Times(2)
			mockDataset.On("Next").Return(core.Example{}, false).Once() // End the loop

			// Set up the teacher in MIPRO if needed
			if mipro.teacherStudent.Teacher == nil {
				mockTeacher := new(testutil.MockLLM)
				mockTeacher.On("Generate", mock.Anything, mock.Anything, mock.Anything).Return(
					&core.LLMResponse{Content: "Test response"}, nil)
				mipro.teacherStudent.Teacher = mockTeacher
			}
			// Instruction generation must succeed so Compile reaches the
			// failing search strategy under test.
			if mipro.instructionGenerator.PromptModel == nil {
				mockPrompt := new(testutil.MockLLM)
				mockPrompt.On("Generate", mock.Anything, mock.Anything, mock.Anything).Return(
					&core.LLMResponse{Content: "Test instruction"}, nil)
				mipro.instructionGenerator.PromptModel = mockPrompt
			}

			// Run the test
			_, err := mipro.Compile(ctx, program, dataset, nil)

			// Assertions
			assert.Error(t, err)
			assert.Contains(t, err.Error(), "search failed")

			// Verify expectations were met
			mockDataset.AssertExpectations(t)
			mockStrategy.AssertExpectations(t)
		})

		t.Run("Completes a single-trial run", func(t *testing.T) {
			ctx := context.Background()
			mipro := createTestMIPRO(t)
			mockStrategy := new(MockSearchStrategy)
			mockStrategy.On("Initialize", mock.Anything).Return(nil).Once()
			mipro.searchStrategy = mockStrategy
			program := createTestProgram()
			dataset := createTestDataset()
			mockDataset := dataset.(*testutil.MockDataset)

			sampleExample := core.Example{Inputs: map[string]any{"prompt": "converge_test"}}
			mockTeacher := new(testutil.MockLLM)
			mockTeacher.On("Generate", mock.Anything, mock.Anything, mock.Anything).Return(
				&core.LLMResponse{Content: "Test response"}, nil).Times(2)
			mipro.teacherStudent.Teacher = mockTeacher
			mockLLM := new(testutil.MockLLM)
			mockLLM.On("Generate", mock.Anything, mock.Anything, mock.Anything).Return(
				&core.LLMResponse{Content: "test instruction"}, nil).Maybe()
			mipro.instructionGenerator.PromptModel = mockLLM

			// Mock setup for convergence test
			mockStrategy.On("SuggestParams", ctx).Return(map[string]any{"module_0_instruction": float64(0)}, nil).Once()

			mockStrategy.On("UpdateResults", mock.Anything, 0.8).Return(nil).Maybe()

			mockDataset.On("Reset").Return().Once()
			mockDataset.On("Next").Return(sampleExample, true).Twice()
			mockDataset.On("Next").Return(core.Example{}, false).Once()

			mockStrategy.On("UpdateResults", mock.Anything, 0.8).Return(nil).Maybe()

			start := time.Now()
			optimizedProgram, err := mipro.Compile(ctx, program, dataset, nil)

			assert.NoError(t, err)
			assert.NotNil(t, optimizedProgram)
			assert.True(t, time.Since(start) < time.Second)
			mockStrategy.AssertExpectations(t)
			mockDataset.AssertExpectations(t)
		})

		t.Run("Tracks and returns the best negative-scoring candidate", func(t *testing.T) {
			mipro := createTestMIPRO(t)
			mipro.metric = func(example, prediction map[string]any, ctx context.Context) float64 {
				if prediction["instruction"] == "original" {
					return -1
				}
				return -0.5
			}

			strategy := new(MockSearchStrategy)
			strategy.On("SuggestParams", mock.Anything).Return(
				map[string]any{"module_0_instruction": float64(0)}, nil).Once()
			strategy.On("UpdateResults", mock.Anything, -0.5).Return(nil).Once()
			mipro.searchStrategy = strategy

			module := newStaticCandidateTestModule("original")
			program := core.NewProgramWithForwardFactory(
				map[string]core.Module{"test": module},
				func(modules map[string]core.Module) func(context.Context, map[string]any) (map[string]any, error) {
					return func(ctx context.Context, inputs map[string]any) (map[string]any, error) {
						return map[string]any{"instruction": modules["test"].GetSignature().Instruction}, nil
					}
				},
			)
			dataset := testutil.NewMockDataset([]core.Example{{
				Inputs:  map[string]any{"input": "value"},
				Outputs: map[string]any{"output": "expected"},
			}})

			best, err := mipro.runOptimizationLoop(
				context.Background(),
				program,
				dataset.Examples,
				nil,
				map[int][]string{0: {"negative candidate"}},
				miproMetricScorer(mipro.metric),
			)

			require.NoError(t, err)
			require.Contains(t, best.Modules, "test")
			assert.Equal(t, "negative candidate", best.Modules["test"].GetSignature().Instruction)
			assert.Equal(t, -0.5, mipro.state.BestScore)
			strategy.AssertExpectations(t)
		})
	})

	t.Run("Metrics and State Tracking", func(t *testing.T) {
		t.Run("Correctly tracks optimization metrics", func(t *testing.T) {
			mipro := createTestMIPRO(t)

			mipro.updateMetrics(0.8, &core.TokenInfo{
				PromptTokens:     100,
				CompletionTokens: 50,
			})

			assert.Len(t, mipro.metrics.OptimizationHistory, 1)
			assert.Equal(t, 100, mipro.metrics.TokenUsage.PromptTokens)
		})

		t.Run("State updates reflect optimization progress", func(t *testing.T) {
			mipro := createTestMIPRO(t)
			testProg := createTestProgram()

			mipro.updateOptimizationState(
				map[string]any{"param": "test"},
				0.9,
				testProg,
			)

			assert.Equal(t, 1, mipro.state.CurrentIteration)
			assert.Equal(t, 0.9, mipro.state.BestScore)
			assert.NotEmpty(t, mipro.state.SuccessfulPatterns)
		})
	})

	t.Run("Search Strategy Integration", func(t *testing.T) {
		t.Run("Successfully uses TPE search strategy", func(t *testing.T) {
			ctx := context.Background()
			mipro := createTestMIPRO(t)

			program := createTestProgram()
			dataset := createTestDataset()

			// Demonstration and instruction generation need working models.
			mockLLM := new(testutil.MockLLM)
			mockLLM.On("Generate", mock.Anything, mock.Anything, mock.Anything).Return(
				&core.LLMResponse{Content: "test content"}, nil).Maybe()
			mipro.teacherStudent.Teacher = mockLLM
			mipro.instructionGenerator.PromptModel = mockLLM

			// The legacy cursor is consumed once at the Compile boundary.
			mockDataset := dataset.(*testutil.MockDataset)
			mockDataset.On("Reset").Return().Once()
			mockDataset.On("Next").Return(core.Example{Inputs: map[string]any{"prompt": "tpe_test"}}, true).Maybe()
			mockDataset.On("Next").Return(core.Example{Inputs: map[string]any{"prompt": "tpe_test2"}}, true).Maybe()
			mockDataset.On("Next").Return(core.Example{}, false).Maybe()

			optimizedProgram, err := mipro.Compile(ctx, program, dataset, nil)

			assert.NoError(t, err)
			assert.NotNil(t, optimizedProgram)
			mockDataset.AssertExpectations(t)
		})
	})
}

// Helper functions for testing.
func createTestMIPRO(t *testing.T) *MIPRO {
	t.Helper()

	metric := func(example, prediction map[string]any, ctx context.Context) float64 {
		return 0.8 // Return a constant score for testing
	}

	mipro := NewMIPRO(metric,
		WithMode(LightMode),
		WithNumTrials(1),
		WithTeacherSettings(map[string]any{
			"temperature": 0.5,
		}),
	)

	// Initialize search strategy with mock for testing
	mipro.searchStrategy = NewMockTPEOptimizer(0.25, 42)
	err := mipro.searchStrategy.Initialize(SearchConfig{
		MaxTrials: 5,
		ParamSpace: map[string][]any{
			"module_0_instruction": {0, 1, 2}, // Assuming we have 3 instruction candidates
		},
	})
	if err != nil {
		t.Fatalf("Failed to initialize search strategy: %v", err)
	}

	return mipro
}

func createTestProgram() core.Program {
	p := modules.NewPredict(core.NewSignature([]core.InputField{{Name: "prompt"}}, []core.OutputField{{Name: "completion"}}).WithInstruction("Test Instruction")).WithTextOutput()
	p.SetLLM(&gepaLoopLLM{generate: func(string) (*core.LLMResponse, error) { return &core.LLMResponse{Content: "completion: ok"}, nil }})
	return core.NewProgramFromModule("test", p)
}

func createTestDataset() core.Dataset {
	examples := []core.Example{
		{
			Inputs:  map[string]any{"prompt": "test1"},
			Outputs: map[string]any{"completion": "result1"},
		},
		{
			Inputs:  map[string]any{"prompt": "test2"},
			Outputs: map[string]any{"completion": "result2"},
		},
	}

	return testutil.NewMockDataset(examples)
}

// Test options

func TestMIPROOptions(t *testing.T) {
	metric := func(example, prediction map[string]any, ctx context.Context) float64 {
		return 1.0
	}

	mipro := NewMIPRO(metric,
		WithMode(LightMode),
		WithNumTrials(10),
	)

	assert.Equal(t, LightMode, mipro.config.Mode)
	assert.Equal(t, 10, mipro.config.NumTrials)
}

func TestMIPROCreateCandidateProgram_UsesDeterministicModuleOrder(t *testing.T) {
	mipro := createTestMIPRO(t)
	baseProgram := core.NewProgramWithForwardFactory(
		map[string]core.Module{
			"beta":  newStaticCandidateTestModule("beta base"),
			"alpha": newStaticCandidateTestModule("alpha base"),
		},
		func(modules map[string]core.Module) func(context.Context, map[string]any) (map[string]any, error) {
			return func(ctx context.Context, inputs map[string]any) (map[string]any, error) {
				return map[string]any{"output": "ok"}, nil
			}
		},
	)

	candidate := mipro.createCandidateProgram(
		baseProgram,
		map[string]any{
			"module_0_instruction": float64(0),
			"module_1_instruction": float64(0),
		},
		nil,
		map[int][]string{
			0: {"alpha tuned"},
			1: {"beta tuned"},
		},
	)

	modules := candidate.GetModules()
	if assert.Len(t, modules, 2) {
		assert.Equal(t, "alpha tuned", modules[0].GetSignature().Instruction)
		assert.Equal(t, "beta tuned", modules[1].GetSignature().Instruction)
	}
}

func TestMIPROCompileResetsStateAndMaterializesLegacyDatasetOnce(t *testing.T) {
	strategy := new(MockSearchStrategy)
	strategy.On("Initialize", mock.Anything).Return(nil).Twice()
	strategy.On("SuggestParams", mock.Anything).Return(map[string]any{}, nil).Twice()
	strategy.On("UpdateResults", mock.Anything, 0.8).Return(nil).Twice()

	model := new(testutil.MockLLM)
	mipro := NewMIPRO(
		func(example, prediction map[string]any, ctx context.Context) float64 { return 0.8 },
		WithNumTrials(1),
		WithSearchStrategy(strategy),
		WithModels(model, model),
	)
	// Keep this test focused on Compile's search lifecycle rather than teacher
	// or instruction-model calls.
	mipro.maxBootstrappedDemos = 0
	mipro.instructionGenerator.MaxCandidates = 0

	program := core.NewProgramWithForwardFactory(
		map[string]core.Module{"test": newStaticCandidateTestModule("base")},
		func(modules map[string]core.Module) func(context.Context, map[string]any) (map[string]any, error) {
			return func(ctx context.Context, inputs map[string]any) (map[string]any, error) {
				return modules["test"].Process(ctx, inputs)
			}
		},
	)
	dataset := testutil.NewMockDataset([]core.Example{{
		Inputs:  map[string]any{"input": "sample"},
		Outputs: map[string]any{"output": "ok"},
	}})
	dataset.On("Reset").Return().Twice()
	dataset.On("Next").Return().Times(4)

	_, firstErr := mipro.Compile(context.Background(), program, dataset, nil)
	_, secondErr := mipro.Compile(context.Background(), program, dataset, nil)
	require.NoError(t, firstErr)
	require.NoError(t, secondErr)
	strategy.AssertNumberOfCalls(t, "Initialize", 2)
	assert.Equal(t, 1, mipro.state.CurrentIteration, "each Compile should start with fresh optimization state")
	strategy.AssertExpectations(t)
	dataset.AssertExpectations(t)
}

func TestMIPROCompileExamples(t *testing.T) {
	strategy := new(MockSearchStrategy)
	strategy.On("Initialize", mock.Anything).Return(nil).Once()
	strategy.On("SuggestParams", mock.Anything).Return(map[string]any{}, nil).Once()
	strategy.On("UpdateResults", mock.Anything, 0.8).Return(nil).Once()

	model := new(testutil.MockLLM)
	mipro := NewMIPRO(
		func(example, prediction map[string]any, ctx context.Context) float64 { return 0.8 },
		WithNumTrials(1),
		WithSearchStrategy(strategy),
		WithModels(model, model),
	)
	mipro.maxBootstrappedDemos = 0
	mipro.instructionGenerator.MaxCandidates = 0

	program := core.NewProgramWithForwardFactory(
		map[string]core.Module{"test": newStaticCandidateTestModule("base")},
		func(modules map[string]core.Module) func(context.Context, map[string]any) (map[string]any, error) {
			return func(ctx context.Context, inputs map[string]any) (map[string]any, error) {
				return modules["test"].Process(ctx, inputs)
			}
		},
	)
	examples := []core.Example{{
		Inputs:  map[string]any{"input": "sample"},
		Outputs: map[string]any{"output": "ok"},
	}}

	var compiler core.ExamplesCompiler = mipro
	optimized, err := compiler.CompileExamples(context.Background(), program, examples, nil)
	require.NoError(t, err)
	assert.NotNil(t, optimized.Modules)
	strategy.AssertExpectations(t)
}

func TestMIPROCompileExamplesUsesInvocationMetric(t *testing.T) {
	tests := []struct {
		name              string
		constructorMetric miproMetric
	}{
		{
			name: "overrides constructor metric",
			constructorMetric: func(example, prediction map[string]any, ctx context.Context) float64 {
				return -1
			},
		},
		{name: "works without constructor metric"},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			strategy := new(MockSearchStrategy)
			strategy.On("Initialize", mock.Anything).Return(nil).Once()
			strategy.On("SuggestParams", mock.Anything).Return(map[string]any{}, nil).Once()
			strategy.On("UpdateResults", mock.Anything, 0.25).Return(nil).Once()

			model := new(testutil.MockLLM)
			mipro := NewMIPRO(
				tt.constructorMetric,
				WithNumTrials(1),
				WithSearchStrategy(strategy),
				WithModels(model, model),
			)
			mipro.maxBootstrappedDemos = 0
			mipro.instructionGenerator.MaxCandidates = 0

			program := core.NewProgramWithForwardFactory(
				map[string]core.Module{"test": newStaticCandidateTestModule("base")},
				func(modules map[string]core.Module) func(context.Context, map[string]any) (map[string]any, error) {
					return func(ctx context.Context, inputs map[string]any) (map[string]any, error) {
						return modules["test"].Process(ctx, inputs)
					}
				},
			)
			examples := []core.Example{{
				Inputs:  map[string]any{"input": "sample"},
				Outputs: map[string]any{"output": "ok"},
			}}

			_, err := mipro.CompileExamples(
				context.Background(),
				program,
				examples,
				func(expected, actual map[string]any) float64 { return 0.25 },
			)
			require.NoError(t, err)
			assert.Equal(t, 0.25, mipro.state.BestScore)
			strategy.AssertExpectations(t)
		})
	}
}

func TestMIPROCompileDoesNotConsumeDatasetBeforePreparationSucceeds(t *testing.T) {
	newDataset := func() *testutil.MockDataset {
		dataset := testutil.NewMockDataset([]core.Example{{
			Inputs:  map[string]any{"input": "sample"},
			Outputs: map[string]any{"output": "ok"},
		}})
		dataset.On("Reset").Return().Maybe()
		dataset.On("Next").Return().Maybe()
		return dataset
	}

	t.Run("canceled context", func(t *testing.T) {
		strategy := new(MockSearchStrategy)
		mipro := NewMIPRO(
			func(example, prediction map[string]any, ctx context.Context) float64 { return 1 },
			WithSearchStrategy(strategy),
		)
		dataset := newDataset()
		ctx, cancel := context.WithCancel(context.Background())
		cancel()

		_, err := mipro.Compile(ctx, core.Program{}, dataset, nil)
		assert.ErrorIs(t, err, context.Canceled)
		dataset.AssertNotCalled(t, "Reset")
		dataset.AssertNotCalled(t, "Next")
	})

	t.Run("search initialization failure", func(t *testing.T) {
		initErr := fmt.Errorf("initialize search")
		strategy := new(MockSearchStrategy)
		strategy.On("Initialize", mock.MatchedBy(func(config SearchConfig) bool {
			// ModuleChain.Clone gives both slots their own instruction.
			return config.ParamSpace["module_1_instruction"] != nil
		})).Return(initErr).Once()
		mipro := NewMIPRO(
			func(example, prediction map[string]any, ctx context.Context) float64 { return 1 },
			WithSearchStrategy(strategy),
		)
		dataset := newDataset()

		p := newStaticCandidateTestModule("seed")
		program := core.NewProgramFromModule("chain", core.NewModuleChain(p, p))
		_, err := mipro.Compile(t.Context(), program, dataset, nil)
		assert.ErrorIs(t, err, initErr)
		dataset.AssertNotCalled(t, "Reset")
		dataset.AssertNotCalled(t, "Next")
		strategy.AssertExpectations(t)
	})
}

func TestMIPROCompileFailureReturnsOriginalProgram(t *testing.T) {
	seed := newStaticCandidateTestModule("seed")
	program := core.NewProgramFromModule("task", seed)
	for _, entry := range []string{"Compile", "CompileWithScorer"} {
		t.Run(entry, func(t *testing.T) {
			m := createTestMIPRO(t)
			m.instructionGenerator.MaxCandidates = 0
			var result core.Program
			var err error
			if entry == "Compile" {
				result, err = m.Compile(t.Context(), program, testutil.NewMockDataset(nil), nil)
			} else {
				result, err = m.CompileWithScorer(t.Context(), program, nil, nil)
			}
			require.ErrorContains(t, err, "no examples evaluated")
			require.Same(t, seed, result.Modules["task"])
		})
	}
}

func TestMIPRORunOptimizationLoop_PropagatesUpdateResultsError(t *testing.T) {
	mipro := createTestMIPRO(t)
	strategy := new(MockSearchStrategy)
	params := map[string]any{"module_0_instruction": float64(0)}
	updateErr := errors.New(errors.Unknown, "search state rejected result")
	strategy.On("SuggestParams", mock.Anything).Return(params, nil).Once()
	strategy.On("UpdateResults", params, mock.AnythingOfType("float64")).Return(updateErr).Once()
	mipro.searchStrategy = strategy
	mipro.config.NumTrials = 1

	program := core.NewProgramWithForwardFactory(
		map[string]core.Module{"test": newStaticCandidateTestModule("base")},
		func(modules map[string]core.Module) func(context.Context, map[string]any) (map[string]any, error) {
			return func(ctx context.Context, inputs map[string]any) (map[string]any, error) {
				return modules["test"].Process(ctx, inputs)
			}
		},
	)
	dataset := testutil.NewMockDataset([]core.Example{{
		Inputs:  map[string]any{"input": "sample"},
		Outputs: map[string]any{"output": "ok"},
	}})

	_, err := mipro.runOptimizationLoop(
		context.Background(),
		program,
		dataset.Examples,
		nil,
		map[int][]string{0: {"candidate"}},
		miproMetricScorer(mipro.metric),
	)
	require.Error(t, err)
	assert.ErrorIs(t, err, updateErr)
	assert.Contains(t, err.Error(), "failed to update search results")
	strategy.AssertExpectations(t)
}

// MockTPEOptimizer implements a simplified version of Tree-structured Parzen Estimators for testing.
type MockTPEOptimizer struct {
	gamma float64
	seed  int64
}

// NewMockTPEOptimizer creates a new mock TPE optimizer instance for testing.
func NewMockTPEOptimizer(gamma float64, seed int64) SearchStrategy {
	return &MockTPEOptimizer{
		gamma: gamma,
		seed:  seed,
	}
}

func (t *MockTPEOptimizer) SuggestParams(ctx context.Context) (map[string]any, error) {
	// Simplified implementation for testing
	return map[string]any{
		"module_0_instruction": float64(0), // Return float64 as expected by the code
	}, nil
}

func (t *MockTPEOptimizer) UpdateResults(params map[string]any, score float64) error {
	return nil
}

func (t *MockTPEOptimizer) GetBestParams() (map[string]any, float64) {
	return map[string]any{"module_0_instruction": float64(0)}, 1.0
}

func (t *MockTPEOptimizer) Initialize(config SearchConfig) error {
	return nil
}

// Mock implementations for testing.
type MockSearchStrategy struct {
	mock.Mock
}

func (m *MockSearchStrategy) SuggestParams(ctx context.Context) (map[string]any, error) {
	args := m.Called(ctx)
	result := args.Get(0)
	if result == nil {
		return nil, args.Error(1)
	}
	return result.(map[string]any), args.Error(1)
}

func (m *MockSearchStrategy) UpdateResults(params map[string]any, score float64) error {
	args := m.Called(params, score)
	return args.Error(0)
}

func (m *MockSearchStrategy) GetBestParams() (map[string]any, float64) {
	args := m.Called()
	return args.Get(0).(map[string]any), args.Get(1).(float64)
}

func (m *MockSearchStrategy) Initialize(config SearchConfig) error {
	args := m.Called(config)
	return args.Error(0)
}

// Benchmark tests for MIPRO optimizer using shared benchmark utilities

// BenchmarkMIPRO runs comprehensive benchmarks for MIPRO optimizer.
func BenchmarkMIPRO(b *testing.B) {
	datasets := testutil.CreateBenchmarkDatasets()
	configs := testutil.StandardBenchmarkConfigs()

	testCases := []struct {
		name       string
		datasetKey string
		configKey  string
	}{
		{"Fast_Tiny", "tiny", "fast"},
		{"Fast_Small", "small", "fast"},
		{"Standard_Small", "small", "standard"},
		{"Standard_Medium", "medium", "standard"},
		{"Comprehensive_Medium", "medium", "comprehensive"},
	}

	for _, tc := range testCases {
		b.Run(tc.name, func(b *testing.B) {
			dataset := datasets[tc.datasetKey]
			config := configs[tc.configKey]

			// Create program
			signature := core.NewSignature(
				[]core.InputField{{Field: core.NewField("question", core.WithDescription("The question to answer"))}},
				[]core.OutputField{{Field: core.NewField("answer", core.WithDescription("The answer to the question"))}},
			)
			predictor := modules.NewPredict(signature)
			program := testutil.CreateBenchmarkProgram(predictor)

			// Create MIPRO optimizer with config
			// Convert testutil.BenchmarkAccuracyMetric to MIPRO metric signature
			miproMetric := func(example, prediction map[string]any, ctx context.Context) float64 {
				return testutil.BenchmarkAccuracyMetric(example, prediction)
			}

			mipro := NewMIPRO(
				miproMetric,
				WithMode(LightMode), // Use light mode for benchmarks
				WithNumTrials(config.NumTrials),
				WithMaxLabeledDemos(3),
			)

			// Setup mock LLM
			mockLLM := setupMIPROBenchmarkLLM()

			predictor = program.Modules["predictor"].(*modules.Predict)
			predictor.SetLLM(mockLLM)

			ctx := context.Background()
			benchDataset := testutil.BenchmarkDatasetFromExamples(dataset.Examples)

			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				_, err := mipro.Compile(ctx, program, benchDataset, nil)
				if err != nil {
					b.Fatalf("MIPRO compilation failed: %v", err)
				}
			}
		})
	}
}

// BenchmarkMIPRODatasetScaling tests performance across different dataset sizes.
func BenchmarkMIPRODatasetScaling(b *testing.B) {
	datasets := testutil.CreateBenchmarkDatasets()
	config := testutil.StandardBenchmarkConfigs()["fast"] // Use fast config for scaling tests

	for name, dataset := range datasets {
		b.Run(fmt.Sprintf("Dataset_%s_%d", name, dataset.Size), func(b *testing.B) {
			signature := core.NewSignature(
				[]core.InputField{{Field: core.NewField("question", core.WithDescription("The question to answer"))}},
				[]core.OutputField{{Field: core.NewField("answer", core.WithDescription("The answer to the question"))}},
			)
			predictor := modules.NewPredict(signature)
			program := testutil.CreateBenchmarkProgram(predictor)

			miproMetric := func(example, prediction map[string]any, ctx context.Context) float64 {
				return testutil.BenchmarkAccuracyMetric(example, prediction)
			}

			mipro := NewMIPRO(
				miproMetric,
				WithMode(LightMode),
				WithNumTrials(config.NumTrials),
				WithMaxLabeledDemos(3),
			)

			mockLLM := setupMIPROBenchmarkLLM()

			predictor = program.Modules["predictor"].(*modules.Predict)
			predictor.SetLLM(mockLLM)

			ctx := context.Background()
			benchDataset := testutil.BenchmarkDatasetFromExamples(dataset.Examples)

			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				_, err := mipro.Compile(ctx, program, benchDataset, nil)
				if err != nil {
					b.Fatalf("MIPRO compilation failed: %v", err)
				}
			}
		})
	}
}

// BenchmarkMIPROParameterTuning tests performance with different parameter configurations.
func BenchmarkMIPROParameterTuning(b *testing.B) {
	dataset := testutil.CreateBenchmarkDatasets()["small"] // Use small dataset for parameter testing

	parameterTests := []struct {
		name      string
		mode      RunMode
		numTrials int
		maxDemos  int
	}{
		{"LightMode_Trials3", LightMode, 3, 3},
		{"LightMode_Trials5", LightMode, 5, 3},
		{"LightMode_Trials8", LightMode, 8, 3},
		{"LightMode_Demos5", LightMode, 5, 5},
		{"LightMode_Demos8", LightMode, 5, 8},
	}

	for _, pt := range parameterTests {
		b.Run(pt.name, func(b *testing.B) {
			signature := core.NewSignature(
				[]core.InputField{{Field: core.NewField("question", core.WithDescription("The question to answer"))}},
				[]core.OutputField{{Field: core.NewField("answer", core.WithDescription("The answer to the question"))}},
			)
			predictor := modules.NewPredict(signature)
			program := testutil.CreateBenchmarkProgram(predictor)

			miproMetric := func(example, prediction map[string]any, ctx context.Context) float64 {
				return testutil.BenchmarkAccuracyMetric(example, prediction)
			}

			mipro := NewMIPRO(
				miproMetric,
				WithMode(pt.mode),
				WithNumTrials(pt.numTrials),
				WithMaxLabeledDemos(pt.maxDemos),
			)

			mockLLM := setupMIPROBenchmarkLLM()

			predictor = program.Modules["predictor"].(*modules.Predict)
			predictor.SetLLM(mockLLM)

			ctx := context.Background()
			benchDataset := testutil.BenchmarkDatasetFromExamples(dataset.Examples)

			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				_, err := mipro.Compile(ctx, program, benchDataset, nil)
				if err != nil {
					b.Fatalf("MIPRO compilation failed: %v", err)
				}
			}
		})
	}
}

// BenchmarkMIPROMode compares different optimization modes.
func BenchmarkMIPROMode(b *testing.B) {
	dataset := testutil.CreateBenchmarkDatasets()["small"]

	modeTests := []struct {
		name string
		mode RunMode
	}{
		{"LightMode", LightMode},
		{"MediumMode", MediumMode},
	}

	for _, mt := range modeTests {
		b.Run(mt.name, func(b *testing.B) {
			signature := core.NewSignature(
				[]core.InputField{{Field: core.NewField("question", core.WithDescription("The question to answer"))}},
				[]core.OutputField{{Field: core.NewField("answer", core.WithDescription("The answer to the question"))}},
			)
			predictor := modules.NewPredict(signature)
			program := testutil.CreateBenchmarkProgram(predictor)

			miproMetric := func(example, prediction map[string]any, ctx context.Context) float64 {
				return testutil.BenchmarkAccuracyMetric(example, prediction)
			}

			mipro := NewMIPRO(
				miproMetric,
				WithMode(mt.mode),
				WithNumTrials(3), // Keep trials low for mode comparison
				WithMaxLabeledDemos(3),
			)

			mockLLM := setupMIPROBenchmarkLLM()

			predictor = program.Modules["predictor"].(*modules.Predict)
			predictor.SetLLM(mockLLM)

			ctx := context.Background()
			benchDataset := testutil.BenchmarkDatasetFromExamples(dataset.Examples)

			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				_, err := mipro.Compile(ctx, program, benchDataset, nil)
				if err != nil {
					b.Fatalf("MIPRO compilation failed: %v", err)
				}
			}
		})
	}
}

// BenchmarkMIPROTrials tests performance scaling with number of trials.
func BenchmarkMIPROTrials(b *testing.B) {
	dataset := testutil.CreateBenchmarkDatasets()["small"]

	trialTests := []struct {
		name      string
		numTrials int
	}{
		{"Trials3", 3},
		{"Trials5", 5},
		{"Trials8", 8},
		{"Trials10", 10},
	}

	for _, tt := range trialTests {
		b.Run(tt.name, func(b *testing.B) {
			signature := core.NewSignature(
				[]core.InputField{{Field: core.NewField("question", core.WithDescription("The question to answer"))}},
				[]core.OutputField{{Field: core.NewField("answer", core.WithDescription("The answer to the question"))}},
			)
			predictor := modules.NewPredict(signature)
			program := testutil.CreateBenchmarkProgram(predictor)

			miproMetric := func(example, prediction map[string]any, ctx context.Context) float64 {
				return testutil.BenchmarkAccuracyMetric(example, prediction)
			}

			mipro := NewMIPRO(
				miproMetric,
				WithMode(LightMode),
				WithNumTrials(tt.numTrials),
				WithMaxLabeledDemos(3),
			)

			mockLLM := setupMIPROBenchmarkLLM()

			predictor = program.Modules["predictor"].(*modules.Predict)
			predictor.SetLLM(mockLLM)

			ctx := context.Background()
			benchDataset := testutil.BenchmarkDatasetFromExamples(dataset.Examples)

			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				_, err := mipro.Compile(ctx, program, benchDataset, nil)
				if err != nil {
					b.Fatalf("MIPRO compilation failed: %v", err)
				}
			}
		})
	}
}

// setupMIPROBenchmarkLLM creates a mock LLM configured for MIPRO benchmarks.
func setupMIPROBenchmarkLLM() *MockLLM {
	mockLLM := &MockLLM{}
	mockLLM.On("Generate", mock.Anything, mock.Anything, mock.Anything).Return(&core.LLMResponse{Content: "test response"}, nil)
	mockLLM.On("GetModelName").Return("benchmark-model")
	mockLLM.On("Capabilities").Return([]core.Capability{core.CapabilityCompletion})
	mockLLM.On("ProviderName").Return("benchmark")
	mockLLM.On("ModelID").Return("benchmark-model-id")
	return mockLLM
}

// TestGenerateDemonstrationUsesLabeledExampleWithoutPrompt covers programs
// whose input is not named "prompt". Before the fix they failed with
// "teacher generation failed, missing prompt".
func TestGenerateDemonstrationUsesLabeledExampleWithoutPrompt(t *testing.T) {
	teacher := new(testutil.MockLLM)
	optimizer := &TeacherStudentOptimizer{Teacher: teacher}
	labeled := core.Example{
		Inputs:  map[string]any{"question": "2+2?"},
		Outputs: map[string]any{"answer": "4"},
	}

	demo, err := optimizer.GenerateDemonstration(context.Background(), labeled)
	require.NoError(t, err)
	assert.Equal(t, labeled, demo)
	teacher.AssertNotCalled(t, "Generate", mock.Anything, mock.Anything, mock.Anything)

	_, err = optimizer.GenerateDemonstration(context.Background(), core.Example{Inputs: map[string]any{"question": "2+2?"}})
	require.ErrorContains(t, err, "missing prompt")
}

// TestMIPRORunsModeTrialsWithoutNumTrials covers a run configured without
// WithNumTrials. Before the fix it ran zero trials and returned a program no
// metric had compared.
func TestMIPRORunsModeTrialsWithoutNumTrials(t *testing.T) {
	trials := AutoRunSettings[LightMode].NumTrials
	strategy := new(MockSearchStrategy)
	strategy.On("Initialize", mock.Anything).Return(nil).Once()
	strategy.On("SuggestParams", mock.Anything).Return(map[string]any{}, nil).Times(trials)
	strategy.On("UpdateResults", mock.Anything, 0.25).Return(nil).Times(trials)

	model := new(testutil.MockLLM)
	mipro := NewMIPRO(nil, WithMode(LightMode), WithSearchStrategy(strategy), WithModels(model, model))
	mipro.maxBootstrappedDemos = 0
	mipro.instructionGenerator.MaxCandidates = 0

	program := core.NewProgramWithForwardFactory(
		map[string]core.Module{"test": newStaticCandidateTestModule("base")},
		func(modules map[string]core.Module) func(context.Context, map[string]any) (map[string]any, error) {
			return func(ctx context.Context, inputs map[string]any) (map[string]any, error) {
				return modules["test"].Process(ctx, inputs)
			}
		},
	)
	examples := []core.Example{{
		Inputs:  map[string]any{"input": "sample"},
		Outputs: map[string]any{"output": "ok"},
	}}

	_, err := mipro.CompileExamples(context.Background(), program, examples,
		func(expected, actual map[string]any) float64 { return 0.25 })
	require.NoError(t, err)
	strategy.AssertExpectations(t)
}

func TestMIPRODemosHoldOnlyThePredictorsFields(t *testing.T) {
	// The second predictor of a question -> answer -> completion program.
	signature := core.NewSignature(
		[]core.InputField{{Field: core.Field{Name: "answer"}}},
		[]core.OutputField{{Field: core.Field{Name: "completion"}}},
	)
	examples := []core.Example{
		{Inputs: map[string]any{"question": "q0"}, Outputs: map[string]any{"answer": "a0", "completion": "c0"}},
		{Inputs: map[string]any{"question": "q1"}, Outputs: map[string]any{"completion": "c1"}},
	}

	first := modules.NewPredict(core.NewSignature([]core.InputField{{Name: "question"}}, []core.OutputField{{Name: "answer"}}))
	base := core.NewProgramFromModule("pipeline", core.NewModuleChain(first, modules.NewPredict(signature)))
	candidate := new(MIPRO).createCandidateProgram(base, map[string]any{"module_1_demos": 1.0}, [][]core.Example{nil, examples}, nil)
	stages := candidate.Modules["pipeline"].(*core.ModuleChain).Modules
	require.Empty(t, stages[0].(*modules.Predict).GetDemos())
	demos := stages[1].(*modules.Predict).GetDemos()

	// The predictor reads "answer" as an input, so the demo must hold it as
	// one; left among the outputs it rendered as "answer: <nil>".
	require.Equal(t, []core.Example{{
		Inputs:  map[string]any{"answer": "a0"},
		Outputs: map[string]any{"completion": "c0"},
	}}, demos)
}
