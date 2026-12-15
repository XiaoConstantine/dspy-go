package modules

import (
	"context"
	"strings"
	"testing"
	"time"

	"github.com/XiaoConstantine/dspy-go/internal/testutil"
	"github.com/XiaoConstantine/dspy-go/pkg/core"
	"github.com/XiaoConstantine/dspy-go/pkg/errors"
	"github.com/XiaoConstantine/dspy-go/pkg/interceptors"
	"github.com/XiaoConstantine/dspy-go/pkg/internal/predtrace"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/mock"
	"github.com/stretchr/testify/require"
)

type jsonCapablePredictLLM struct {
	*testutil.MockLLM
}

func (m *jsonCapablePredictLLM) Capabilities() []core.Capability {
	return []core.Capability{core.CapabilityChat, core.CapabilityJSON}
}

func TestPredict(t *testing.T) {
	// Create a mock LLM
	mockLLM := new(testutil.MockLLM)

	// Set up the expected behavior
	mockLLM.On("Generate", mock.Anything, mock.Anything, mock.Anything).Return(&core.LLMResponse{
		Content: `answer:
	42
	`,
	}, nil)

	// Create a Predict module
	signature := core.NewSignature(
		[]core.InputField{{Name: "question"}},
		[]core.OutputField{{Field: core.NewField("answer")}},
	)
	predict := NewPredict(signature)
	predict.SetLLM(mockLLM)

	// Test the Process method
	ctx := context.Background()
	ctx = core.WithExecutionState(ctx)

	inputs := map[string]any{"question": "What is the meaning of life?"}
	outputs, err := predict.Process(ctx, inputs)

	// Assert the results
	assert.NoError(t, err)
	assert.Equal(t, "42", outputs["answer"])

	// Verify that the mock was called as expected
	mockLLM.AssertExpectations(t)
	// Verify traces
	spans := core.CollectSpans(ctx)
	require.Len(t, spans, 1)
	span := spans[0]

	inputsMap, _ := span.Annotations["inputs"].(map[string]any)
	question, _ := inputsMap["question"].(string)

	outputsMap, _ := span.Annotations["outputs"].(map[string]any)
	answer, _ := outputsMap["answer"].(string)

	assert.Contains(t, question, "What is the meaning of life?")
	assert.Contains(t, answer, "4")
}

func TestPredict_WithLLMError(t *testing.T) {
	// Create a mock LLM
	mockLLM := new(testutil.MockLLM)

	// Set up the expected behavior with an error
	expectedErr := errors.New(errors.LLMGenerationFailed, "LLM service unavailable")
	mockLLM.On("Generate", mock.Anything, mock.Anything, mock.Anything).Return((*core.LLMResponse)(nil), expectedErr)
	mockLLM.On("ModelID").Return("test-model")

	// Create a Predict module
	signature := core.NewSignature(
		[]core.InputField{{Name: "question"}},
		[]core.OutputField{{Field: core.NewField("answer")}},
	)
	predict := NewPredict(signature)
	predict.SetLLM(mockLLM)

	// Test the Process method with an error
	ctx := context.Background()
	ctx = core.WithExecutionState(ctx)

	inputs := map[string]any{"question": "What is the meaning of life?"}
	outputs, err := predict.Process(ctx, inputs)

	// Assert the results
	assert.Error(t, err)
	assert.Nil(t, outputs)
	assert.Contains(t, err.Error(), "failed to generate prediction")

	// Verify that the mock was called as expected
	mockLLM.AssertExpectations(t)
}

func TestPredict_WithMissingInput(t *testing.T) {
	// Create a mock LLM
	mockLLM := new(testutil.MockLLM)

	// Create a Predict module
	signature := core.NewSignature(
		[]core.InputField{{Name: "question"}},
		[]core.OutputField{{Field: core.NewField("answer")}},
	)
	predict := NewPredict(signature)
	predict.SetLLM(mockLLM)

	// Test the Process method with missing input
	ctx := context.Background()
	ctx = core.WithExecutionState(ctx)

	// Empty inputs map will cause validation to fail
	inputs := map[string]any{}
	outputs, err := predict.Process(ctx, inputs)

	// Assert the results
	assert.Error(t, err)
	assert.Nil(t, outputs)
	assert.Contains(t, err.Error(), "input validation failed")
}

func TestPredict_WithGenerateOptions(t *testing.T) {
	// Create a mock LLM that can capture the generate options
	mockLLM := new(testutil.MockLLM)

	var capturedOpts []core.GenerateOption

	// Set up the expected behavior
	mockLLM.On("Generate", mock.Anything, mock.Anything, mock.MatchedBy(func(opts []core.GenerateOption) bool {
		capturedOpts = opts
		return true
	})).Return(&core.LLMResponse{
		Content: "answer: Test response",
	}, nil)

	// Create a Predict module with default options
	signature := core.NewSignature(
		[]core.InputField{{Name: "question"}},
		[]core.OutputField{{Field: core.NewField("answer")}},
	)
	predict := NewPredict(signature)
	predict.SetLLM(mockLLM)

	// Add default options
	predict.WithDefaultOptions(
		core.WithGenerateOptions(
			core.WithTemperature(0.8),
			core.WithMaxTokens(1000),
		),
	)

	// Call with additional process-specific options
	ctx := context.Background()
	inputs := map[string]any{"question": "Test question"}
	_, err := predict.Process(ctx, inputs,
		core.WithGenerateOptions(
			core.WithTemperature(0.5), // Override temperature
		),
	)

	// Verify results
	assert.NoError(t, err)
	assert.NotEmpty(t, capturedOpts)

	// We can't directly test the options since they're opaque functions,
	// but we can verify the mock was called with some options
	mockLLM.AssertExpectations(t)
}

func TestPredict_ParseSignatureEndToEnd(t *testing.T) {
	signature, err := core.ParseSignature("question -> answer")
	require.NoError(t, err)
	mockLLM := new(testutil.MockLLM)
	mockLLM.On("Generate", mock.Anything, mock.AnythingOfType("string"), mock.AnythingOfType("[]core.GenerateOption")).
		Return(&core.LLMResponse{Content: "answer:\n42"}, nil).Once()
	predict := NewPredict(signature)
	predict.SetLLM(mockLLM)

	outputs, err := predict.Process(context.Background(), map[string]any{"question": "meaning?"})
	require.NoError(t, err)
	assert.Equal(t, "42", outputs["answer"])
	mockLLM.AssertExpectations(t)
}

func TestPredict_StructuredOutputUsesDemosAndMergedOptions(t *testing.T) {
	signature := core.NewSignature(
		[]core.InputField{{Field: core.NewField("question")}},
		[]core.OutputField{{Field: core.NewField("answer")}},
	).WithInstruction("Answer precisely")
	mockBase := new(testutil.MockLLM)
	mockLLM := &jsonCapablePredictLLM{MockLLM: mockBase}
	var capturedPrompt string
	var capturedOptions *core.GenerateOptions
	mockBase.On("GenerateWithJSON", mock.Anything, mock.MatchedBy(func(prompt string) bool {
		capturedPrompt = prompt
		return true
	}), mock.MatchedBy(func(options []core.GenerateOption) bool {
		capturedOptions = core.NewGenerateOptions()
		for _, option := range options {
			option(capturedOptions)
		}
		return true
	})).Return(map[string]any{"answer": "Paris"}, nil).Once()

	predict := NewPredict(signature).WithStructuredOutput()
	predict.SetLLM(mockLLM)
	predict.SetDemos([]core.Example{{
		Inputs:  map[string]any{"question": "Demo question"},
		Outputs: map[string]any{"answer": "Demo answer"},
	}})
	predict.WithDefaultOptions(core.WithGenerateOptions(core.WithMaxTokens(123)))

	outputs, err := predict.Process(context.Background(), map[string]any{"question": "Capital?"},
		core.WithGenerateOptions(core.WithTemperature(0.2)))
	require.NoError(t, err)
	assert.Equal(t, "Paris", outputs["answer"])
	assert.Contains(t, capturedPrompt, "Answer precisely")
	assert.Contains(t, capturedPrompt, "Demo question")
	assert.Contains(t, capturedPrompt, "Demo answer")
	require.NotNil(t, capturedOptions)
	assert.Equal(t, 123, capturedOptions.MaxTokens)
	assert.Equal(t, 0.2, capturedOptions.Temperature)
	assert.False(t, predict.IsXMLModeEnabled())
	mockBase.AssertExpectations(t)
}

func TestPredict_StructuredOutputPreservesExtraFields(t *testing.T) {
	signature := core.NewSignature(
		[]core.InputField{{Field: core.NewField("question")}},
		[]core.OutputField{{Field: core.NewField("answer")}},
	)
	mockBase := new(testutil.MockLLM)
	mockLLM := &jsonCapablePredictLLM{MockLLM: mockBase}
	mockBase.On("GenerateWithJSON", mock.Anything, mock.AnythingOfType("string"), mock.AnythingOfType("[]core.GenerateOption")).
		Return(map[string]any{
			"answer":         "Paris",
			"provider_trace": "trace-123",
		}, nil).Once()
	predict := NewPredict(signature).WithStructuredOutput()
	predict.SetLLM(mockLLM)

	outputs, err := predict.Process(context.Background(), map[string]any{"question": "Capital?"})
	require.NoError(t, err)
	assert.Equal(t, "Paris", outputs["answer"])
	assert.Equal(t, "trace-123", outputs["provider_trace"], "structured Predict must preserve extra JSON fields like the interceptor path")
	mockBase.AssertExpectations(t)
}

func TestPredict_StructuredOutputDisablesDefaultXMLAndFallsBackToText(t *testing.T) {
	signature := core.NewSignature(
		[]core.InputField{{Field: core.NewField("question")}},
		[]core.OutputField{
			{Field: core.NewField("answer")},
			{Field: core.NewField("confidence")},
		},
	)

	t.Run("unsupported JSON", func(t *testing.T) {
		mockLLM := new(testutil.MockLLM)
		mockLLM.On("Generate", mock.Anything, mock.AnythingOfType("string"), mock.AnythingOfType("[]core.GenerateOption")).
			Return(&core.LLMResponse{Content: "answer:\nParis\nconfidence:\nhigh"}, nil).Once()
		predict := NewPredict(signature)
		assert.True(t, predict.IsXMLModeEnabled())
		predict.WithStructuredOutput()
		assert.False(t, predict.IsXMLModeEnabled())
		predict.SetLLM(mockLLM)

		outputs, err := predict.Process(context.Background(), map[string]any{"question": "Capital?"})
		require.NoError(t, err)
		assert.Equal(t, "Paris", outputs["answer"])
		assert.Equal(t, "high", outputs["confidence"])
		assert.NotContains(t, outputs, "response")
		mockLLM.AssertExpectations(t)
	})

	t.Run("JSON generation error", func(t *testing.T) {
		mockBase := new(testutil.MockLLM)
		mockLLM := &jsonCapablePredictLLM{MockLLM: mockBase}
		mockBase.On("GenerateWithJSON", mock.Anything, mock.AnythingOfType("string"), mock.AnythingOfType("[]core.GenerateOption")).
			Return((map[string]any)(nil), errors.New(errors.LLMGenerationFailed, "JSON failed")).Once()
		mockBase.On("Generate", mock.Anything, mock.AnythingOfType("string"), mock.AnythingOfType("[]core.GenerateOption")).
			Return(&core.LLMResponse{Content: "answer:\nParis\nconfidence:\nmedium"}, nil).Once()
		predict := NewPredict(signature).WithStructuredOutput()
		predict.SetLLM(mockLLM)

		applied := 0
		outputs, err := predict.Process(t.Context(), question, func(*core.ModuleOptions) { applied++ })
		require.NoError(t, err)
		assert.Equal(t, 1, applied, "JSON fallback must reuse the call options")
		assert.Equal(t, "Paris", outputs["answer"])
		assert.Equal(t, "medium", outputs["confidence"])
		assert.NotContains(t, outputs, "response")
		mockBase.AssertExpectations(t)
	})

	t.Run("cancellation stops fallback", func(t *testing.T) {
		ctx, cancel := context.WithCancel(t.Context())
		defer cancel()
		model := &jsonCapablePredictLLM{MockLLM: new(testutil.MockLLM)}
		model.On("GenerateWithJSON", mock.Anything, mock.Anything, mock.Anything).
			Run(func(mock.Arguments) { cancel() }).Return(nil, context.Canceled).Once()
		predict := NewPredict(signature).WithStructuredOutput()
		predict.SetLLM(model)
		_, err := predict.Process(ctx, question)
		require.ErrorIs(t, err, context.Canceled)
		model.AssertExpectations(t)
	})
}

func TestPredict_ClonePreservesStructuredOutputMode(t *testing.T) {
	predict := NewPredict(core.NewSignature(
		[]core.InputField{{Field: core.NewField("question")}},
		[]core.OutputField{{Field: core.NewField("answer")}},
	)).WithStructuredOutputConfig(interceptors.StructuredOutputConfig{StrictSchema: true})

	cloned := predict.Clone().(*Predict)
	require.NotNil(t, cloned.structuredOutputConfig)
	assert.NotSame(t, predict.structuredOutputConfig, cloned.structuredOutputConfig)
	assert.True(t, cloned.structuredOutputConfig.StrictSchema)
	assert.False(t, cloned.IsXMLModeEnabled())
	_, _, err := cloned.InstructionArtifacts()
	assert.ErrorContains(t, err, "output/interceptor behavior")
}

func TestPredict_SetLLMUpdatesEmbeddedBaseModule(t *testing.T) {
	signature := core.NewSignature(
		[]core.InputField{{Name: "question"}},
		[]core.OutputField{{Field: core.NewField("answer")}},
	)

	predict := NewPredict(signature)
	mockLLM := new(testutil.MockLLM)

	predict.SetLLM(mockLLM)

	assert.Same(t, mockLLM, predict.LLM)
	assert.Same(t, mockLLM, predict.BaseModule.LLM)
}

func TestPredict_CloneIsolatesPromptState(t *testing.T) {
	original := NewPredict(qaSignature("answer"))
	original.SetDemos([]core.Example{{
		Inputs:  map[string]any{"question": "Capital of France?"},
		Outputs: map[string]any{"answer": "Paris"},
	}})

	candidate := original.Clone().(*Predict)
	sig := candidate.GetSignature()
	sig.Inputs[0].Description = "A geography question"
	sig.Outputs[0].Prefix = "City:"
	candidate.SetSignature(sig)
	candidate.GetDemos()[0].Inputs["question"] = "Capital of Italy?"
	candidate.GetDemos()[0].Outputs["answer"] = "Rome"

	assert.Empty(t, original.GetSignature().Inputs[0].Description)
	assert.Equal(t, "answer:", original.GetSignature().Outputs[0].Prefix)
	assert.Equal(t, "Capital of France?", original.GetDemos()[0].Inputs["question"])
	assert.Equal(t, "Paris", original.GetDemos()[0].Outputs["answer"])
}

func TestPredict_ClonePreservesEmbeddedLLM(t *testing.T) {
	signature := core.NewSignature(
		[]core.InputField{{Name: "question"}},
		[]core.OutputField{{Field: core.NewField("answer")}},
	)

	original := NewPredict(signature)
	mockLLM := new(testutil.MockLLM)
	original.SetLLM(mockLLM)

	cloned := original.Clone().(*Predict)

	assert.Same(t, mockLLM, cloned.LLM)
	assert.Same(t, mockLLM, cloned.BaseModule.LLM)
}

func TestPredict_ProcessUsesRuntimeLLMWhenModuleLLMUnset(t *testing.T) {
	signature := core.NewSignature(
		[]core.InputField{{Name: "question"}},
		[]core.OutputField{{Field: core.NewField("answer")}},
	)

	runtimeLLM := new(testutil.MockLLM)
	runtimeLLM.On("Generate", mock.Anything, mock.Anything, mock.Anything).Return(&core.LLMResponse{
		Content: "answer: runtime",
	}, nil).Once()

	globalLLM := new(testutil.MockLLM)
	original := core.GetDefaultLLM()
	core.GlobalConfig.DefaultLLM = globalLLM
	t.Cleanup(func() {
		core.GlobalConfig.DefaultLLM = original
	})

	predict := NewPredict(signature)

	ctx := core.WithExecutionState(context.Background())
	ctx = core.WithRuntime(ctx, &core.Runtime{DefaultLLM: runtimeLLM})

	outputs, err := predict.Process(ctx, map[string]any{"question": "Which model?"})

	require.NoError(t, err)
	assert.Equal(t, "runtime", outputs["answer"])
	runtimeLLM.AssertExpectations(t)
	globalLLM.AssertNotCalled(t, "Generate", mock.Anything, mock.Anything, mock.Anything)
}

func TestPredict_ProcessResolvesGlobalDefaultAtExecutionTime(t *testing.T) {
	signature := core.NewSignature(
		[]core.InputField{{Name: "question"}},
		[]core.OutputField{{Field: core.NewField("answer")}},
	)

	initialLLM := new(testutil.MockLLM)
	activeLLM := new(testutil.MockLLM)
	activeLLM.On("Generate", mock.Anything, mock.Anything, mock.Anything).Return(&core.LLMResponse{
		Content: "answer: global",
	}, nil).Once()

	original := core.GetDefaultLLM()
	core.GlobalConfig.DefaultLLM = initialLLM
	t.Cleanup(func() {
		core.GlobalConfig.DefaultLLM = original
	})

	predict := NewPredict(signature)
	core.GlobalConfig.DefaultLLM = activeLLM

	ctx := core.WithExecutionState(context.Background())
	outputs, err := predict.Process(ctx, map[string]any{"question": "Which global?"})

	require.NoError(t, err)
	assert.Equal(t, "global", outputs["answer"])
	activeLLM.AssertExpectations(t)
	initialLLM.AssertNotCalled(t, "Generate", mock.Anything, mock.Anything, mock.Anything)
}

func TestPredict_GetLLMIdentifierFallsBackToGlobalDefault(t *testing.T) {
	signature := core.NewSignature(
		[]core.InputField{{Name: "question"}},
		[]core.OutputField{{Field: core.NewField("answer")}},
	)

	globalLLM := new(testutil.MockLLM)
	globalLLM.On("ProviderName").Return("global-provider").Once()
	globalLLM.On("ModelID").Return("global-model").Once()

	original := core.GetDefaultLLM()
	core.GlobalConfig.DefaultLLM = globalLLM
	t.Cleanup(func() {
		core.GlobalConfig.DefaultLLM = original
	})

	predict := NewPredict(signature)

	assert.Equal(t, map[string]string{
		"provider": "global-provider",
		"model":    "global-model",
	}, predict.GetLLMIdentifier())
	globalLLM.AssertExpectations(t)
}

func TestPredict_WithStreamHandler(t *testing.T) {
	// Create a mock LLM
	mockLLM := new(testutil.MockLLM)

	// Setup streaming
	streamConfig := &testutil.MockStreamConfig{
		Content:   "answer: Streaming response",
		ChunkSize: 5,
		TokenCounts: &core.TokenInfo{
			PromptTokens: 10,
		},
	}

	// Set up the mock behavior for streaming
	mockLLM.On("StreamGenerate", mock.Anything, mock.Anything, mock.Anything).Return(streamConfig, nil)

	// Create a Predict module
	signature := core.NewSignature(
		[]core.InputField{{Name: "question"}},
		[]core.OutputField{{Field: core.NewField("answer")}},
	)
	predict := NewPredict(signature)
	predict.SetLLM(mockLLM)

	// Create a handler to collect chunks
	var chunks []string
	done := 0
	handler := func(chunk core.StreamChunk) error {
		if chunk.Done {
			done++
		}
		if !chunk.Done && chunk.Error == nil {
			chunks = append(chunks, chunk.Content)
		}
		return nil
	}

	// Process with streaming
	ctx := context.Background()
	inputs := map[string]any{"question": "Stream test"}
	outputs, err := predict.Process(ctx, inputs, core.WithStreamHandler(handler))

	// Verify results
	assert.NoError(t, err)
	assert.NotNil(t, outputs)
	assert.Greater(t, len(chunks), 0, "Should have received some chunks")
	assert.Equal(t, 1, done)

	// Verify the mock was called with streaming
	mockLLM.AssertExpectations(t)
}

func TestPredict_DefaultStreamHandler(t *testing.T) {
	stream := &scriptedLLM{replies: []string{"answer: Paris"}}
	predict := NewPredict(qaSignature("answer")).WithTextOutput()
	predict.SetLLM(stream)
	var text string
	predict.WithDefaultOptions(core.WithStreamHandler(func(chunk core.StreamChunk) error {
		text += chunk.Content
		return nil
	}))
	outputs, err := predict.Process(t.Context(), question)
	require.NoError(t, err)
	assert.Equal(t, "answer: Paris", text)
	assert.Equal(t, "Paris", outputs["answer"])
}

func TestPredict_CacheUsesEffectiveGenerationOptions(t *testing.T) {
	cache := interceptors.NewMemoryCache()
	defer cache.Stop()
	model := &scriptedLLM{replies: []string{"answer: default", "answer: zero", "answer: one", "answer: short"}}
	p := NewPredict(qaSignature("answer")).WithTextOutput()
	p.SetLLM(model)
	p.SetInterceptors([]core.ModuleInterceptor{interceptors.CachingModuleInterceptor(cache, time.Hour)})
	check := func(want string, opts ...core.Option) {
		t.Helper()
		out, err := p.Process(t.Context(), question, opts...)
		require.NoError(t, err)
		assert.Equal(t, want, out["answer"])
	}
	check("default")
	p.WithDefaultOptions(core.WithGenerateOptions(core.WithTemperature(0)))
	check("zero")
	check("one", core.WithGenerateOptions(core.WithTemperature(1)))
	p.WithDefaultOptions(core.WithGenerateOptions(core.WithTemperature(1)))
	check("one")
	check("short", core.WithGenerateOptions(core.WithMaxTokens(1)))
	check("zero", core.WithGenerateOptions(core.WithTemperature(0)))
	assert.Equal(t, 4, model.calls)
}

func TestPredict_CacheBypassesStreams(t *testing.T) {
	cache := interceptors.NewMemoryCache()
	defer cache.Stop()
	model := &scriptedLLM{replies: []string{"answer: cached", "answer: first", "answer: second"}}
	p := NewPredict(qaSignature("answer")).WithTextOutput()
	p.SetLLM(model)
	p.SetInterceptors([]core.ModuleInterceptor{interceptors.CachingModuleInterceptor(cache, time.Hour)})
	_, err := p.Process(t.Context(), question)
	require.NoError(t, err)
	var text strings.Builder
	stream := core.WithStreamHandler(func(chunk core.StreamChunk) error {
		text.WriteString(chunk.Content)
		return nil
	})
	_, err = p.Process(t.Context(), question, stream)
	require.NoError(t, err)
	assert.Equal(t, "answer: first", text.String())
	text.Reset()
	_, err = p.WithDefaultOptions(stream).Process(t.Context(), question)
	require.NoError(t, err)
	assert.Equal(t, "answer: second", text.String())
	out, err := p.WithDefaultOptions().Process(t.Context(), question)
	require.NoError(t, err)
	assert.Equal(t, "cached", out["answer"])
	assert.Equal(t, 3, model.calls)
}

func TestPredict_CacheUsesEffectiveModel(t *testing.T) {
	cache := interceptors.NewMemoryCache()
	defer cache.Stop()
	p := NewPredict(qaSignature("answer")).WithTextOutput()
	p.SetInterceptors([]core.ModuleInterceptor{interceptors.CachingModuleInterceptor(cache, time.Hour)})
	newModel := func(id string) *testutil.MockLLM {
		model := new(testutil.MockLLM)
		model.On("ModelID").Return(id)
		model.On("Generate", mock.Anything, mock.Anything, mock.Anything).Return(&core.LLMResponse{Content: "answer: " + id}, nil).Once()
		return model
	}
	a, b := newModel("alpha"), newModel("beta")
	for _, tc := range []struct {
		local, runtime core.LLM
		want           string
	}{
		{nil, a, "alpha"},
		{nil, b, "beta"},
		{nil, a, "alpha"},
		{b, a, "beta"},
	} {
		p.SetLLM(tc.local)
		ctx := core.WithRuntime(t.Context(), &core.Runtime{DefaultLLM: tc.runtime})
		out, err := p.Process(ctx, question)
		require.NoError(t, err)
		assert.Equal(t, tc.want, out["answer"])
	}
	a.AssertExpectations(t)
	b.AssertExpectations(t)
}

func TestPredict_CacheSeparatesOutputModes(t *testing.T) {
	for _, order := range [][]string{{"text", "json"}, {"json", "text"}} {
		t.Run(order[0]+" first", func(t *testing.T) {
			cache := interceptors.NewMemoryCache()
			defer cache.Stop()
			model := &jsonCapablePredictLLM{new(testutil.MockLLM)}
			model.On("Generate", mock.Anything, mock.Anything, mock.Anything).Return(&core.LLMResponse{Content: "answer: text"}, nil).Once()
			model.On("GenerateWithJSON", mock.Anything, mock.Anything, mock.Anything).Return(map[string]any{"answer": "json"}, nil).Once()
			model.On("GenerateWithJSON", mock.Anything, mock.Anything, mock.Anything).Return(map[string]any{"answer": "strict"}, nil).Once()
			sig := qaSignature("answer")
			modes := map[string]*Predict{
				"text":   NewPredict(sig).WithTextOutput(),
				"json":   NewPredict(sig).WithStructuredOutput(),
				"strict": NewPredict(sig).WithStructuredOutputConfig(interceptors.StructuredOutputConfig{StrictSchema: true, IncludeDescriptions: true}),
			}
			for range 2 {
				for _, mode := range append(order, "strict") {
					p := modes[mode]
					p.SetLLM(model)
					out, err := p.ProcessWithInterceptors(t.Context(), question, []core.ModuleInterceptor{interceptors.CachingModuleInterceptor(cache, time.Hour)})
					require.NoError(t, err)
					assert.Equal(t, mode, out["answer"])
				}
			}
			model.AssertExpectations(t)
		})
	}
}

func TestOutputModeChangesPreserveInterceptors(t *testing.T) {
	c := NewChainOfThought(qaSignature("answer"))
	calls := 0
	c.SetInterceptors([]core.ModuleInterceptor{func(_ context.Context, _ map[string]any, _ *core.ModuleInfo, _ core.ModuleHandler, _ ...core.Option) (map[string]any, error) {
		calls++
		return map[string]any{"answer": "cached"}, nil
	}})
	for i, change := range []func(){
		func() { c.Predict.WithTextOutput() },
		func() { c.Predict.WithStructuredOutput() },
		func() { c.WithAdapter(jsonOnly()) },
		func() { c.WithStructuredOutput() },
		func() { c.Predict.SetXMLConfig(interceptors.DefaultXMLConfig()) },
	} {
		change()
		require.Len(t, c.GetInterceptors(), 1)
		out, err := c.Process(t.Context(), question)
		require.NoError(t, err)
		require.Equal(t, "cached", out["answer"])
		require.Equal(t, i+1, calls)
	}
}

func TestApplyXMLInterceptors_SelectsPredictionFormat(t *testing.T) {
	for name, module := range map[string]core.InterceptableModule{
		"text":    NewPredict(qaSignature("answer")).WithTextOutput(),
		"xml":     NewChainOfThought(qaSignature("answer")),
		"adapter": NewChainOfThought(qaSignature("answer")).WithAdapter(jsonOnly()),
	} {
		t.Run(name, func(t *testing.T) {
			model := new(testutil.MockLLM)
			model.On("Generate", mock.Anything, mock.Anything, mock.Anything).Run(func(args mock.Arguments) {
				assert.Equal(t, 1, strings.Count(args.String(1), "Please format your response using the following XML structure"))
			}).Return(&core.LLMResponse{Content: "<rationale>because</rationale><answer>Paris</answer>"}, nil).Once()
			module.SetLLM(model)
			calls := 0
			module.SetInterceptors([]core.ModuleInterceptor{func(ctx context.Context, in map[string]any, _ *core.ModuleInfo, next core.ModuleHandler, opts ...core.Option) (map[string]any, error) {
				calls++
				return next(ctx, in, opts...)
			}})
			for range 2 {
				require.NoError(t, interceptors.ApplyXMLInterceptors(module, interceptors.DefaultXMLConfig()))
			}
			out, err := module.Process(t.Context(), question)
			require.NoError(t, err)
			assert.Equal(t, "Paris", out["answer"])
			assert.Equal(t, 1, calls)
			model.AssertExpectations(t)
		})
	}
}

func TestChainOfThought_XMLWithInterceptors(t *testing.T) {
	c := NewChainOfThought(qaSignature("answer"))
	model := new(testutil.MockLLM)
	model.On("Generate", mock.Anything, mock.Anything, mock.Anything).Run(func(args mock.Arguments) {
		assert.Equal(t, 1, strings.Count(args.String(1), "Please format your response using the following XML structure"))
	}).Return(&core.LLMResponse{Content: "<rationale>because</rationale><answer>Paris</answer>"}, nil)
	c.SetLLM(model)
	calls := 0
	log := func(ctx context.Context, in map[string]any, _ *core.ModuleInfo, next core.ModuleHandler, opts ...core.Option) (map[string]any, error) {
		calls++
		return next(ctx, in, opts...)
	}
	c.SetInterceptors(append(c.GetInterceptors(), log))
	for _, chain := range [][]core.ModuleInterceptor{nil, {}, {log}, c.GetInterceptors()} {
		out, err := c.ProcessWithInterceptors(t.Context(), question, chain)
		require.NoError(t, err)
		assert.Equal(t, "Paris", out["answer"])
	}
	assert.Equal(t, 3, calls)
}

func TestChainOfThought_CacheSeparatesReasoningConfig(t *testing.T) {
	cache := interceptors.NewMemoryCache()
	defer cache.Stop()
	model := &jsonCapablePredictLLM{new(testutil.MockLLM)}
	model.On("GenerateWithJSON", mock.Anything, mock.Anything, mock.Anything).
		Return(map[string]any{"answer": "Paris", "reasoning": "capital"}, nil).Twice()
	c := NewChainOfThought(qaSignature("answer"))
	c.SetLLM(model)
	for _, include := range []bool{true, false, true} {
		config := interceptors.DefaultChainOfThoughtStructuredConfig()
		config.IncludeReasoningInOutput = include
		c.WithStructuredOutputConfig(config)
		c.SetInterceptors([]core.ModuleInterceptor{interceptors.CachingModuleInterceptor(cache, time.Hour)})
		out, err := c.Process(t.Context(), question)
		require.NoError(t, err)
		assert.Equal(t, "Paris", out["answer"])
		_, present := out["reasoning"]
		assert.Equal(t, include, present)
	}
	model.AssertExpectations(t)
}

func TestChainOfThought_CachedReasoning(t *testing.T) {
	cache := interceptors.NewMemoryCache()
	defer cache.Stop()
	c := NewChainOfThought(qaSignature("answer")).WithAdapter(jsonOnly())
	c.SetLLM(&scriptedLLM{replies: []string{`{"reasoning":"test","answer":"ok"}`}})
	c.SetInterceptors([]core.ModuleInterceptor{interceptors.CachingModuleInterceptor(cache, time.Hour)})
	ctx, calls := predtrace.Collect(t.Context(), map[core.Module]string{c.Predict: "cot"})
	for range 2 {
		out, err := c.Process(ctx, question)
		require.NoError(t, err)
		assert.Equal(t, "test", out["rationale"])
	}
	require.Len(t, calls(), 2)
	for _, call := range calls() {
		assert.Equal(t, map[string]any{"reasoning": "test", "answer": "ok"}, call.Outputs)
	}
}

func TestPredict_MultimodalDemos(t *testing.T) {
	image := core.NewImageBlock([]byte{1, 2, 3}, "image/png")
	sig := qaSignature("answer")
	sig.Inputs[0].Type = core.FieldTypeImage
	model := new(testutil.MockLLM)
	check := func(args mock.Arguments) {
		blocks := args.Get(1).([]core.ContentBlock)
		assert.Contains(t, blocks, image)
		var text strings.Builder
		for _, block := range blocks {
			if block.Type == core.FieldTypeImage {
				break
			}
			text.WriteString(block.Text)
		}
		assert.Contains(t, text.String(), "answer: green")
	}
	model.On("GenerateWithContent", mock.Anything, mock.Anything, mock.Anything).Run(check).Return(&core.LLMResponse{Content: "answer: blue"}, nil).Once()
	model.On("StreamGenerateWithContent", mock.Anything, mock.Anything, mock.Anything).Run(check).
		Return(&testutil.MockStreamConfig{Content: "answer: blue"}, nil).Once()
	predict := NewPredict(sig).WithTextOutput()
	predict.SetLLM(model)
	predict.SetDemos([]core.Example{{Inputs: map[string]any{"question": core.NewImageBlock([]byte{7}, "image/png")}, Outputs: map[string]any{"answer": "green"}}})
	_, err := predict.Process(t.Context(), map[string]any{"question": image})
	require.NoError(t, err)
	outputs, err := predict.Process(t.Context(), map[string]any{"question": image}, core.WithStreamHandler(func(core.StreamChunk) error { return nil }))
	require.NoError(t, err)
	assert.Equal(t, "blue", outputs["answer"])
	model.AssertExpectations(t)
}

func TestParseJSONResponse(t *testing.T) {
	// Create a test signature with multiple output fields
	signature := core.NewSignature(
		[]core.InputField{{Name: "input"}},
		[]core.OutputField{
			{Field: core.NewField("rationale", core.WithCustomPrefix("Rationale:"))},
			{Field: core.NewField("answer", core.WithCustomPrefix("Answer:"))},
			{Field: core.NewField("confidence", core.WithCustomPrefix("Confidence:"))},
		},
	)

	tests := []struct {
		name     string
		content  string
		expected string
	}{
		{
			name:     "Valid JSON with all fields",
			content:  "Here's my response:\n\n```json\n{\n  \"rationale\": \"This is the reasoning behind the answer\",\n  \"answer\": \"42\",\n  \"confidence\": \"high\"\n}\n```\n\nThat's the response.",
			expected: "Rationale:\nThis is the reasoning behind the answer\n\nAnswer:\n42\n\nConfidence:\nhigh",
		},
		{
			name:     "Valid JSON with subset of fields",
			content:  "```json\n{\n  \"rationale\": \"Only rationale provided\",\n  \"answer\": \"incomplete\"\n}\n```",
			expected: "Rationale:\nOnly rationale provided\n\nAnswer:\nincomplete",
		},
		{
			name:     "JSON with extra fields (should ignore)",
			content:  "```json\n{\n  \"rationale\": \"Test rationale\",\n  \"answer\": \"test answer\",\n  \"confidence\": \"medium\",\n  \"extra_field\": \"should be ignored\"\n}\n```",
			expected: "Rationale:\nTest rationale\n\nAnswer:\ntest answer\n\nConfidence:\nmedium",
		},
		{
			name:     "JSON with non-string values",
			content:  "```json\n{\n  \"rationale\": \"Number test\",\n  \"answer\": 123,\n  \"confidence\": true\n}\n```",
			expected: "Rationale:\nNumber test\n\nAnswer:\n123\n\nConfidence:\ntrue",
		},
		{
			name:     "Malformed JSON (should fall back)",
			content:  "```json\n{\n  \"rationale\": \"incomplete json\"\n  \"answer\": \"missing comma\"\n}\n```",
			expected: "```json\n{\n  \"rationale\": \"incomplete json\"\n  \"answer\": \"missing comma\"\n}\n```",
		},
		{
			name:     "No JSON markers (should fall back)",
			content:  "This is just plain text\nrationale: Some reasoning\nanswer: Some answer",
			expected: "This is just plain text\nrationale: Some reasoning\nanswer: Some answer",
		},
		{
			name:     "Empty JSON object",
			content:  "```json\n{}\n```",
			expected: "",
		},
		{
			name:     "Missing closing marker (should fall back)",
			content:  "```json\n{\n  \"rationale\": \"test\",\n  \"answer\": \"test\"\n}",
			expected: "```json\n{\n  \"rationale\": \"test\",\n  \"answer\": \"test\"\n}",
		},
		{
			name:     "Multiple JSON blocks (should use first)",
			content:  "First block:\n```json\n{\n  \"rationale\": \"first\",\n  \"answer\": \"first answer\"\n}\n```\n\nSecond block:\n```json\n{\n  \"rationale\": \"second\",\n  \"answer\": \"second answer\"\n}\n```",
			expected: "Rationale:\nfirst\n\nAnswer:\nfirst answer",
		},
		{
			name:     "JSON with newlines in values",
			content:  "```json\n{\n  \"rationale\": \"This is a\\nmulti-line\\nrationale\",\n  \"answer\": \"Simple answer\"\n}\n```",
			expected: "Rationale:\nThis is a\nmulti-line\nrationale\n\nAnswer:\nSimple answer",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			result := parseJSONResponse(tt.content, signature)
			assert.Equal(t, tt.expected, result)
		})
	}
}

func TestParseJSONResponse_EmptySignature(t *testing.T) {
	// Test with signature that has no output fields
	signature := core.NewSignature(
		[]core.InputField{{Name: "input"}},
		[]core.OutputField{},
	)

	content := "```json\n{\n  \"rationale\": \"This won't be used\",\n  \"answer\": \"This won't be used either\"\n}\n```"

	result := parseJSONResponse(content, signature)
	assert.Equal(t, "", result)
}

func TestParseJSONResponse_FieldOrderPreservation(t *testing.T) {
	// Test that fields are processed in signature order, not JSON order
	signature := core.NewSignature(
		[]core.InputField{{Name: "input"}},
		[]core.OutputField{
			{Field: core.NewField("third", core.WithCustomPrefix("Third:"))},
			{Field: core.NewField("first", core.WithCustomPrefix("First:"))},
			{Field: core.NewField("second", core.WithCustomPrefix("Second:"))},
		},
	)

	content := "```json\n{\n  \"first\": \"1st value\",\n  \"second\": \"2nd value\",\n  \"third\": \"3rd value\"\n}\n```"

	expected := "Third:\n3rd value\n\nFirst:\n1st value\n\nSecond:\n2nd value"

	result := parseJSONResponse(content, signature)
	assert.Equal(t, expected, result)
}

// Type-safe Predict module tests

type TestQAInputs struct {
	Question string `dspy:"question,required" description:"The question to answer"`
	Context  string `dspy:"context,required" description:"Context for answering"`
}

type TestQAOutputs struct {
	Answer     string `dspy:"answer" description:"The generated answer" prefix:"Answer:"`
	Confidence int    `dspy:"confidence" description:"Confidence score" prefix:"Confidence:"`
}

func TestPredictTyped(t *testing.T) {
	// Create a mock LLM
	mockLLM := new(testutil.MockLLM)

	// Set up the expected behavior
	mockLLM.On("Generate", mock.Anything, mock.Anything, mock.Anything).Return(&core.LLMResponse{
		Content: `Answer:
		Machine learning is a subset of AI

		Confidence:
		85`,
	}, nil)

	// Create a typed Predict module
	predict := NewTypedPredict[TestQAInputs, TestQAOutputs]()
	predict.SetLLM(mockLLM)

	// Test the ProcessTyped method
	ctx := context.Background()
	ctx = core.WithExecutionState(ctx)

	inputs := TestQAInputs{
		Question: "What is machine learning?",
		Context:  "ML is a type of artificial intelligence",
	}

	outputs, err := predict.ProcessTyped[TestQAInputs, TestQAOutputs](ctx, inputs)

	// Assert the results
	assert.NoError(t, err)
	assert.Contains(t, outputs.Answer, "Machine learning")
	assert.Equal(t, 85, outputs.Confidence)

	// Verify that the mock was called as expected
	mockLLM.AssertExpectations(t)
}

func TestPredictTypedWithValidation(t *testing.T) {
	// Create a mock LLM
	mockLLM := new(testutil.MockLLM)

	// Set up the expected behavior
	mockLLM.On("Generate", mock.Anything, mock.Anything, mock.Anything).Return(&core.LLMResponse{
		Content: `Answer:
		Deep learning uses neural networks

		Confidence:
		90`,
	}, nil)

	// Create a typed Predict module
	predict := NewTypedPredict[TestQAInputs, TestQAOutputs]()
	predict.SetLLM(mockLLM)

	ctx := context.Background()
	ctx = core.WithExecutionState(ctx)

	// Test with valid inputs
	validInputs := TestQAInputs{
		Question: "What is deep learning?",
		Context:  "Deep learning is a subset of machine learning",
	}

	outputs, err := predict.ProcessTypedWithValidation[TestQAInputs, TestQAOutputs](ctx, validInputs)

	// Assert the results
	assert.NoError(t, err)
	assert.Contains(t, outputs.Answer, "Deep learning")
	assert.Equal(t, 90, outputs.Confidence)

	// Verify that the mock was called as expected
	mockLLM.AssertExpectations(t)
}

func TestTypedPredictionUsesSignatureNamesAndChecksPresence(t *testing.T) {
	type In struct {
		Question string
		Retry    bool `dspy:",required"`
	}
	type Out struct {
		Answer string
		OK     bool `dspy:"accepted,required"`
		Count  int  `dspy:",required"`
		Note   *string
	}
	p := NewTypedPredict[In, Out]()
	result := map[string]any{"answer": "Paris", "accepted": false, "count": 0}
	p.SetInterceptors([]core.ModuleInterceptor{func(_ context.Context, in map[string]any, _ *core.ModuleInfo, _ core.ModuleHandler, _ ...core.Option) (map[string]any, error) {
		require.Equal(t, map[string]any{"question": "Capital?", "retry": false}, in)
		return result, nil
	}})
	q := In{Question: "Capital?"}
	out, err := p.ProcessTypedWithValidation[In, Out](t.Context(), q)
	require.NoError(t, err)
	assert.Equal(t, Out{Answer: "Paris"}, out)
	for _, note := range []string{"hello", ""} {
		result["note"] = note
		out, err = p.ProcessTypedWithValidation[In, Out](t.Context(), q)
		require.NoError(t, err)
		assert.Equal(t, &note, out.Note)
	}
	delete(result, "note")

	type Required struct {
		Answer string `dspy:",required"`
	}
	result["answer"] = ""
	_, err = p.ProcessTypedWithValidation[In, Required](t.Context(), q)
	require.ErrorContains(t, err, "required output field 'answer' cannot be empty")
	result["count"] = "not a number"
	_, err = p.ProcessTypedWithValidation[In, Out](t.Context(), q)
	var conversion *errors.Error
	require.ErrorAs(t, err, &conversion)
	assert.Equal(t, errors.InvalidResponse, conversion.Code())
	assert.Equal(t, "Predict", conversion.Fields()["module"])
	result["count"] = 0
	delete(result, "accepted")
	_, err = p.ProcessTypedWithValidation[In, Out](t.Context(), q)
	require.ErrorContains(t, err, "accepted")
}

func TestPredictTypedWithValidation_InvalidInput(t *testing.T) {
	// Create a typed Predict module (no need for mock LLM since validation should fail first)
	predict := NewTypedPredict[TestQAInputs, TestQAOutputs]()

	ctx := context.Background()

	// Test with invalid inputs (missing required field)
	invalidInputs := TestQAInputs{
		Question: "What is AI?",
		// Context missing - should fail validation
	}

	outputs, err := predict.ProcessTypedWithValidation[TestQAInputs, TestQAOutputs](ctx, invalidInputs)

	// Assert that validation failed
	assert.Error(t, err)
	assert.Contains(t, err.Error(), "typed input validation failed")
	assert.Contains(t, err.Error(), "required input field 'context' cannot be empty")
	assert.Empty(t, outputs.Answer)
	assert.Equal(t, 0, outputs.Confidence)
}

func TestPredictTypedWithMapInputs(t *testing.T) {
	// Create a mock LLM
	mockLLM := new(testutil.MockLLM)

	// Set up the expected behavior
	mockLLM.On("Generate", mock.Anything, mock.Anything, mock.Anything).Return(&core.LLMResponse{
		Content: `Answer:
		Artificial intelligence systems

		Confidence:
		95`,
	}, nil)

	// Create a regular Predict module
	signature := core.NewSignature(
		[]core.InputField{
			{Field: core.NewTextField("question", core.WithDescription("The question"))},
			{Field: core.NewTextField("context", core.WithDescription("Context"))},
		},
		[]core.OutputField{
			{Field: core.NewTextField("answer", core.WithCustomPrefix("Answer:"))},
			{Field: core.NewTextField("confidence", core.WithCustomPrefix("Confidence:"))},
		},
	)
	predict := NewPredict(signature).WithTextOutput() // These tests expect prefix-based parsing
	predict.SetLLM(mockLLM)

	ctx := context.Background()

	// Test that ProcessTyped works with map inputs and typed outputs
	legacyInputs := map[string]any{
		"question": "What is AI?",
		"context":  "AI stands for artificial intelligence",
	}

	outputs, err := ProcessTyped[map[string]any, TestQAOutputs](ctx, predict, legacyInputs)

	// Assert the results
	assert.NoError(t, err)
	assert.Contains(t, outputs.Answer, "Artificial intelligence")
	assert.Equal(t, 95, outputs.Confidence)

	// Verify that the mock was called as expected
	mockLLM.AssertExpectations(t)
}

func TestPredictTypedWithMapOutputs(t *testing.T) {
	// Create a mock LLM
	mockLLM := new(testutil.MockLLM)

	// Set up the expected behavior
	mockLLM.On("Generate", mock.Anything, mock.Anything, mock.Anything).Return(&core.LLMResponse{
		Content: `Answer:
		Machine learning algorithms

		Confidence:
		80`,
	}, nil)

	// Create a regular Predict module
	signature := core.NewSignature(
		[]core.InputField{
			{Field: core.NewTextField("question", core.WithDescription("The question"))},
			{Field: core.NewTextField("context", core.WithDescription("Context"))},
		},
		[]core.OutputField{
			{Field: core.NewTextField("answer", core.WithCustomPrefix("Answer:"))},
			{Field: core.NewTextField("confidence", core.WithCustomPrefix("Confidence:"))},
		},
	)
	predict := NewPredict(signature).WithTextOutput() // These tests expect prefix-based parsing
	predict.SetLLM(mockLLM)

	ctx := context.Background()

	// Test that ProcessTyped works with typed inputs and map outputs
	inputs := TestQAInputs{
		Question: "What is ML?",
		Context:  "ML means machine learning",
	}

	outputs, err := ProcessTyped[TestQAInputs, map[string]any](ctx, predict, inputs)

	// Assert the results
	assert.NoError(t, err)

	answer, exists := outputs["answer"]
	assert.True(t, exists)
	assert.Contains(t, answer.(string), "Machine learning")

	confidence, exists := outputs["confidence"]
	assert.True(t, exists)
	assert.Equal(t, "80", confidence.(string))

	// Verify that the mock was called as expected
	mockLLM.AssertExpectations(t)
}

func TestNewTypedPredict(t *testing.T) {
	// Test that NewTypedPredict creates a properly configured module
	predict := NewTypedPredict[TestQAInputs, TestQAOutputs]()

	// Verify the module is properly initialized
	assert.NotNil(t, predict)
	assert.Contains(t, predict.GetDisplayName(), "TypedPredict")
	assert.Equal(t, "Predict", predict.GetModuleType())

	// Verify the signature was properly converted
	signature := predict.GetSignature()
	assert.Len(t, signature.Inputs, 2)
	assert.Len(t, signature.Outputs, 2)

	// Check input fields
	questionField := signature.Inputs[0].Field
	contextField := signature.Inputs[1].Field
	assert.Equal(t, "question", questionField.Name)
	assert.Equal(t, "context", contextField.Name)

	// Check output fields
	answerField := signature.Outputs[0].Field
	confidenceField := signature.Outputs[1].Field
	assert.Equal(t, "answer", answerField.Name)
	assert.Equal(t, "confidence", confidenceField.Name)
	assert.Equal(t, "Answer:", answerField.Prefix)
	assert.Equal(t, "Confidence:", confidenceField.Prefix)
}

// Benchmark type-safe vs legacy processing.
func BenchmarkPredictTyped(b *testing.B) {
	mockLLM := new(testutil.MockLLM)
	mockLLM.On("Generate", mock.Anything, mock.Anything, mock.Anything).Return(&core.LLMResponse{
		Content: "Answer:\nTest answer\n\nConfidence:\n85",
	}, nil)

	predict := NewTypedPredict[TestQAInputs, TestQAOutputs]()
	predict.SetLLM(mockLLM)

	ctx := context.Background()
	inputs := TestQAInputs{
		Question: "Test question",
		Context:  "Test context",
	}

	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		_, err := ProcessTyped[TestQAInputs, TestQAOutputs](ctx, predict, inputs)
		if err != nil {
			b.Fatal(err)
		}
	}
}

func BenchmarkPredictLegacy(b *testing.B) {
	mockLLM := new(testutil.MockLLM)
	mockLLM.On("Generate", mock.Anything, mock.Anything, mock.Anything).Return(&core.LLMResponse{
		Content: "Answer:\nTest answer\n\nConfidence:\n85",
	}, nil)

	signature := core.NewSignature(
		[]core.InputField{
			{Field: core.NewTextField("question", core.WithDescription("The question"))},
			{Field: core.NewTextField("context", core.WithDescription("Context"))},
		},
		[]core.OutputField{
			{Field: core.NewTextField("answer", core.WithCustomPrefix("Answer:"))},
			{Field: core.NewTextField("confidence", core.WithCustomPrefix("Confidence:"))},
		},
	)
	predict := NewPredict(signature)
	predict.SetLLM(mockLLM)

	ctx := context.Background()
	inputs := map[string]any{
		"question": "Test question",
		"context":  "Test context",
	}

	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		_, err := predict.Process(ctx, inputs)
		if err != nil {
			b.Fatal(err)
		}
	}
}

func TestPredict_WithXMLOutput(t *testing.T) {
	// Test XML output functionality in Predict module
	signature := core.NewSignature(
		[]core.InputField{{Name: "question"}},
		[]core.OutputField{{Field: core.NewField("answer")}},
	)
	predict := NewPredict(signature)

	// Mock LLM
	mockLLM := new(testutil.MockLLM)
	predict.SetLLM(mockLLM)

	// Test 1: Predict without XML output (default behavior)
	t.Run("without_xml_output", func(t *testing.T) {
		assert.False(t, predict.IsXMLModeEnabled())
		assert.Nil(t, predict.GetXMLConfig())
	})

	// Test 2: Enable XML output
	t.Run("enable_xml_output", func(t *testing.T) {
		xmlConfig := interceptors.DefaultXMLConfig().
			WithMaxSize(1024).
			WithStrictParsing(true)

		predict.WithXMLOutput(xmlConfig)

		assert.True(t, predict.IsXMLModeEnabled())
		assert.NotNil(t, predict.GetXMLConfig())
		assert.Equal(t, int64(1024), predict.GetXMLConfig().MaxSize)
		assert.True(t, predict.GetXMLConfig().StrictParsing)
	})

	// Test 3: XML config with flexible parsing
	t.Run("flexible_xml_config", func(t *testing.T) {
		xmlConfig := interceptors.FlexibleXMLConfig().
			WithMaxSize(2048).
			WithValidation(true)

		flexiblePredict := NewPredict(signature).WithXMLOutput(xmlConfig)

		assert.True(t, flexiblePredict.IsXMLModeEnabled())
		assert.NotNil(t, flexiblePredict.GetXMLConfig())
		assert.Equal(t, int64(2048), flexiblePredict.GetXMLConfig().MaxSize)
		assert.True(t, flexiblePredict.GetXMLConfig().ValidateXML)
		assert.False(t, flexiblePredict.GetXMLConfig().StrictParsing)
	})

	// Test 4: Chain multiple configuration methods
	t.Run("chained_configuration", func(t *testing.T) {
		xmlConfig := interceptors.SecureXMLConfig()

		chainedPredict := NewPredict(signature).
			WithName("XMLPredict").
			WithXMLOutput(xmlConfig)

		assert.Equal(t, "XMLPredict", chainedPredict.GetDisplayName())
		assert.True(t, chainedPredict.IsXMLModeEnabled())
		assert.NotNil(t, chainedPredict.GetXMLConfig())
	})
}

func TestPredict_XMLOutputIntegration(t *testing.T) {
	// Integration test to ensure XML output works with the underlying module processing
	signature := core.NewSignature(
		[]core.InputField{{Name: "task"}},
		[]core.OutputField{{Field: core.NewField("result")}},
	)

	// Mock LLM with XML responses
	mockLLM := new(testutil.MockLLM)

	// Mock LLM response that would be formatted by XML interceptors
	resp := &core.LLMResponse{Content: `<response><result>Integration test successful</result></response>`}
	mockLLM.On("Generate", mock.Anything, mock.AnythingOfType("string"), mock.AnythingOfType("[]core.GenerateOption")).Return(resp, nil)

	// Create Predict with XML output enabled
	xmlConfig := interceptors.DefaultXMLConfig().
		WithStrictParsing(true).
		WithValidation(true)

	predict := NewPredict(signature).WithXMLOutput(xmlConfig)
	predict.SetLLM(mockLLM)

	// Execute
	ctx := context.Background()
	ctx = core.WithExecutionState(ctx)

	input := map[string]any{"task": "Test XML output integration"}
	result, err := predict.Process(ctx, input)

	assert.NoError(t, err)
	assert.NotNil(t, result)
	assert.Contains(t, result["result"], "Integration test successful")

	// Verify mocks
	mockLLM.AssertExpectations(t)
}

func TestPredictExplicitXMLInterceptorOverridesDefault(t *testing.T) {
	llm := newReplyLLM(t, "<response><final>Paris</final><confidence>high</confidence></response>",
		"<response><answer>Rome</answer><confidence>high</confidence></response>")
	p := NewPredict(qaSignature("answer", "confidence"))
	p.SetLLM(llm)
	config := interceptors.StrictXMLConfig().WithCustomTag("answer", "final")
	p.SetInterceptors([]core.ModuleInterceptor{interceptors.XMLModuleInterceptor(config)})
	out, err := p.Process(t.Context(), question)
	require.NoError(t, err)
	assert.Equal(t, "Paris", out["answer"])
	assert.Equal(t, 1, strings.Count(llm.prompts[0], "Please format your response using"))
	assert.Contains(t, llm.prompts[0], "<final>")
	assert.NotContains(t, llm.prompts[0], "<answer>")

	p.ClearInterceptors()
	out, err = p.Process(t.Context(), question)
	require.NoError(t, err)
	assert.Equal(t, "Rome", out["answer"])
	assert.Contains(t, llm.prompts[1], "<answer>")
	assert.NotContains(t, llm.prompts[1], "<final>")
}

func TestPredict_XMLOutputClone(t *testing.T) {
	config := interceptors.DefaultXMLConfig().WithCustomTag("answer", "city").WithFallback(false)
	original := NewPredict(qaSignature("answer")).WithXMLOutput(config)
	original.SetLLM(newReplyLLM(t, "<city>Paris</city>", "<city>Rome</city>", "<capital>Oslo</capital>", "<city>Berlin</city>"))
	cloned := original.Clone().(*Predict)

	check := func(p *Predict, want string) {
		t.Helper()
		out, err := p.Process(t.Context(), question)
		require.NoError(t, err)
		require.Equal(t, want, out["answer"])
	}
	config.CustomTags["answer"] = "ignored"
	check(original, "Paris")
	next := original.GetXMLConfig()
	next.CustomTags["answer"] = "capital"
	check(original, "Rome")
	original.SetXMLConfig(*next)
	check(original, "Oslo")
	check(cloned, "Berlin")
}

func TestPredict_XMLOutputBackwardCompatibility(t *testing.T) {
	// Test that existing Predict usage continues to work unchanged
	mockLLM := new(testutil.MockLLM)
	mockLLM.On("Generate", mock.Anything, mock.Anything, mock.Anything).Return(&core.LLMResponse{
		Content: `answer: 42`,
	}, nil)

	// Create a standard Predict module (no XML)
	signature := core.NewSignature(
		[]core.InputField{{Name: "question"}},
		[]core.OutputField{{Field: core.NewField("answer")}},
	)
	predict := NewPredict(signature)
	predict.SetLLM(mockLLM)

	// Test that it works exactly as before
	ctx := context.Background()
	ctx = core.WithExecutionState(ctx)

	inputs := map[string]any{"question": "What is the meaning of life?"}
	outputs, err := predict.Process(ctx, inputs)

	assert.NoError(t, err)
	assert.Equal(t, "42", outputs["answer"])
	assert.False(t, predict.IsXMLModeEnabled())
	assert.Nil(t, predict.GetXMLConfig())

	mockLLM.AssertExpectations(t)
}

func TestPredict_XMLModeBypassesParsing(t *testing.T) {
	// Test that XML mode bypasses traditional parsing logic for better performance
	signature := core.NewSignature(
		[]core.InputField{{Name: "input"}},
		[]core.OutputField{{Field: core.NewField("output")}},
	)

	mockLLM := new(testutil.MockLLM)
	// XML interceptors will handle this response
	mockLLM.On("Generate", mock.Anything, mock.AnythingOfType("string"), mock.AnythingOfType("[]core.GenerateOption")).Return(&core.LLMResponse{
		Content: `output: XML interceptor processed result`,
	}, nil)

	// Create Predict with XML output enabled - this uses interceptors instead of traditional parsing
	xmlConfig := interceptors.DefaultXMLConfig()
	predict := NewPredict(signature).WithXMLOutput(xmlConfig)
	predict.SetLLM(mockLLM)

	ctx := context.Background()
	ctx = core.WithExecutionState(ctx)

	inputs := map[string]any{"input": "test input"}
	outputs, err := predict.Process(ctx, inputs)

	assert.NoError(t, err)
	assert.NotNil(t, outputs)

	assert.Equal(t, "output: XML interceptor processed result", outputs["response"])
	assert.True(t, predict.IsXMLModeEnabled(), "XML mode should be enabled")
	assert.NotNil(t, predict.GetXMLConfig(), "XML config should be present")
	assert.Empty(t, predict.GetInterceptors())

	mockLLM.AssertExpectations(t)
}

// TestPredict_XMLMode_RawResponseFix tests the fix for XML interceptor raw response handling.
func TestPredict_XMLMode_RawResponseFix(t *testing.T) {
	// Create a mock LLM that returns markdown-wrapped XML
	mockLLM := new(testutil.MockLLM)

	xmlResponse := "```xml\n<response>\n  <answer>Fixed XML parsing</answer>\n  <confidence>High</confidence>\n</response>\n```"

	mockLLM.On("Generate", mock.Anything, mock.Anything, mock.Anything).Return(&core.LLMResponse{
		Content: xmlResponse,
	}, nil)

	signature := core.NewSignature(
		[]core.InputField{{Name: "question"}},
		[]core.OutputField{
			{Name: "answer"},
			{Name: "confidence"},
		},
	)

	predict := NewPredict(signature).
		WithName("XMLFixTest").
		WithXMLOutput(interceptors.XMLConfig{
			StrictParsing:      false,
			FallbackToText:     true,
			ValidateXML:        false,
			MaxDepth:           10,
			MaxSize:            10000,
			ParseTimeout:       10 * time.Second,
			CustomTags:         make(map[string]string),
			IncludeTypeHints:   false,
			PreserveWhitespace: false,
		})

	predict.SetLLM(mockLLM)

	ctx := context.Background()
	inputs := map[string]any{"question": "Test question"}
	outputs, err := predict.Process(ctx, inputs)

	// Verify the fix works - XML should be parsed correctly
	assert.NoError(t, err)
	assert.Equal(t, "Fixed XML parsing", outputs["answer"])
	assert.Equal(t, "High", outputs["confidence"])

	// Verify raw response is cleaned up (not in final output)
	assert.NotContains(t, outputs, "__raw_response", "Raw response should be cleaned up")

	mockLLM.AssertExpectations(t)
}

// TestPredict_TextMode_NoRawResponse verifies text mode doesn't include raw response.
func TestPredict_TextMode_NoRawResponse(t *testing.T) {
	mockLLM := new(testutil.MockLLM)

	textResponse := "answer: Traditional text answer"

	mockLLM.On("Generate", mock.Anything, mock.Anything, mock.Anything).Return(&core.LLMResponse{
		Content: textResponse,
	}, nil)

	signature := core.NewSignature(
		[]core.InputField{{Name: "question"}},
		[]core.OutputField{{Field: core.NewField("answer")}}, // Use NewField like other tests
	)

	predict := NewPredict(signature) // Text mode (default, no XML)
	predict.SetLLM(mockLLM)

	ctx := context.Background()
	ctx = core.WithExecutionState(ctx) // Add execution state like other tests
	inputs := map[string]any{"question": "test"}
	outputs, err := predict.Process(ctx, inputs)

	assert.NoError(t, err)
	assert.Equal(t, "Traditional text answer", outputs["answer"])
	assert.NotContains(t, outputs, "__raw_response", "Text mode should not include raw response")
	assert.False(t, predict.IsXMLModeEnabled(), "Should not be in XML mode")

	mockLLM.AssertExpectations(t)
}

// TestPredict_XMLMode_ToggleMode tests switching between XML and text modes.
func TestPredict_XMLMode_ToggleMode(t *testing.T) {
	signature := core.NewSignature(
		[]core.InputField{{Name: "input"}},
		[]core.OutputField{{Name: "output"}},
	)

	predict := NewPredict(signature)

	// Initially text mode
	assert.False(t, predict.IsXMLModeEnabled())
	assert.Nil(t, predict.GetXMLConfig())

	// Switch to XML mode
	predict.WithXMLOutput(interceptors.DefaultXMLConfig())
	assert.True(t, predict.IsXMLModeEnabled())
	assert.NotNil(t, predict.GetXMLConfig())
	assert.Empty(t, predict.GetInterceptors())

	// Switch back to text mode
	predict.WithTextOutput()
	assert.False(t, predict.IsXMLModeEnabled())
	assert.Nil(t, predict.GetXMLConfig())
}

// Additional tests: ensure Predict XML mode correctly extracts analyzer fields (analysis + tasks).
func TestPredict_AnalyzerTasksParsing(t *testing.T) {
	// Signature mirrors what the orchestrator analyzer expects
	signature := core.NewSignature(
		[]core.InputField{{Name: "task"}},
		[]core.OutputField{
			{Field: core.NewField("analysis")},
			{Field: core.NewField("tasks")},
		},
	)

	xmlConfig := interceptors.DefaultXMLConfig()

	ctx := context.Background()
	ctx = core.WithExecutionState(ctx)

	t.Run("raw_xml_response", func(t *testing.T) {
		// Create isolated Predict and mock for this subtest
		mockLLM := new(testutil.MockLLM)
		predict := NewPredict(signature).WithXMLOutput(xmlConfig)
		predict.SetLLM(mockLLM)

		// Use same analyzer response as in orchestrator_test.go (Basic Task Processing)
		xmlResp := `<response>
<analysis>Task has been analyzed and broken down into atomic units</analysis>
<tasks>
     <task id="task1" type="test" processor="test" priority="1">
         <description>Test task 1</description>
         <metadata>
             <item key="key">value</item>
         </metadata>
     </task>
</tasks>
</response>`

		mockLLM.On("Generate", mock.Anything, mock.Anything, mock.Anything).
			Return(&core.LLMResponse{Content: xmlResp}, nil)

		outputs, err := predict.Process(ctx, map[string]any{"task": "check"})
		require.NoError(t, err)

		// analysis field should be parsed exactly
		analysis, ok := outputs["analysis"]
		require.True(t, ok)
		require.Equal(t, "Task has been analyzed and broken down into atomic units", analysis)

		// tasks field should contain the inner task id
		tasksVal, ok := outputs["tasks"]
		require.True(t, ok)
		require.Contains(t, tasksVal.(string), "task1")

		mockLLM.AssertExpectations(t)
	})

	t.Run("markdown_code_fence", func(t *testing.T) {
		// Create isolated Predict and mock for this subtest
		mockLLM := new(testutil.MockLLM)
		predict := NewPredict(signature).WithXMLOutput(xmlConfig)
		predict.SetLLM(mockLLM)

		// Use the parallel execution analyzer response from orchestrator_test.go wrapped in a markdown fence
		xmlResp := "```xml\n<response>\n<analysis>Task has been analyzed and decomposed for parallel execution</analysis>\n<tasks>\n     <task id=\"task1\" type=\"test\" processor=\"test\" priority=\"1\">\n         <description>Parallel task 1</description>\n         <metadata>\n             <item key=\"key\">value</item>\n         </metadata>\n     </task>\n     <task id=\"task2\" type=\"test\" processor=\"test\" priority=\"1\">\n         <description>Parallel task 2</description>\n         <metadata>\n             <item key=\"key\">value</item>\n         </metadata>\n     </task>\n</tasks>\n</response>\n```"

		mockLLM.On("Generate", mock.Anything, mock.Anything, mock.Anything).
			Return(&core.LLMResponse{Content: xmlResp}, nil)

		outputs, err := predict.Process(ctx, map[string]any{"task": "check"})
		require.NoError(t, err)

		analysis, ok := outputs["analysis"]
		require.True(t, ok)
		require.Equal(t, "Task has been analyzed and decomposed for parallel execution", analysis)

		tasksVal, ok := outputs["tasks"]
		require.True(t, ok)
		require.Contains(t, tasksVal.(string), "task1")
		require.Contains(t, tasksVal.(string), "task2")

		mockLLM.AssertExpectations(t)
	})
}
