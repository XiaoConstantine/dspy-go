package modules

import (
	"context"
	"fmt"
	"testing"

	testutil "github.com/XiaoConstantine/dspy-go/internal/testutil"
	"github.com/XiaoConstantine/dspy-go/pkg/core"
	"github.com/XiaoConstantine/dspy-go/pkg/errors"
	"github.com/XiaoConstantine/dspy-go/pkg/interceptors"
	"github.com/XiaoConstantine/dspy-go/pkg/internal/predtrace"
	"github.com/XiaoConstantine/dspy-go/pkg/tools"

	models "github.com/XiaoConstantine/mcp-go/pkg/model"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/mock"
	"github.com/stretchr/testify/require"
)

func TestReAct(t *testing.T) {
	mockLLM := new(testutil.MockLLM)
	// Removed unused schema definition
	mockTool := testutil.NewMockTool("test_tool") // Use the actual tool name
	mockTool.On("Name").Return("test_tool")
	mockTool.On("Description").Return("A test tool for ReAct testing")
	mockTool.On("InputSchema").Return(models.InputSchema{
		Type: "object",
		Properties: map[string]models.ParameterSchema{
			"question": {
				Type:        "string",
				Description: "The question to ask the tool",
				Required:    true,
			},
		},
	})
	mockTool.On("Validate", mock.AnythingOfType("map[string]interface {}")).Return(nil)
	expectedArgs := map[string]any{"question": "What is the meaning of life?"}
	mockTool.On("Execute", mock.Anything, expectedArgs).Return(
		core.ToolResult{Data: "Tool execution result"}, nil,
	)
	resp1 := &core.LLMResponse{Content: `
  thought:
  I should use the tool

  action:
  <action><tool_name>test_tool</tool_name><arguments><arg key="question">What is the meaning of life?</arg></arguments></action>
  `}
	resp2 := &core.LLMResponse{Content: `
  thought:
  I have the answer

  action:
  <action><tool_name>Finish</tool_name></action>

  answer:
  42
  `}

	mockLLM.On("Generate", mock.Anything, mock.AnythingOfType("string"), mock.AnythingOfType("[]core.GenerateOption")).Return(resp1,
		nil).Once()
	mockLLM.On("Generate", mock.Anything, mock.AnythingOfType("string"), mock.AnythingOfType("[]core.GenerateOption")).Return(resp2,
		nil).Once()

	// Create registry and add mock tool
	registry := tools.NewInMemoryToolRegistry()
	err := registry.Register(mockTool)
	require.NoError(t, err)

	signature := core.NewSignature(
		[]core.InputField{{Name: "question"}},
		[]core.OutputField{{Field: core.NewField("answer")}},
	)
	// Removed old tool slice initialization
	react := NewReAct(signature, registry, 2)
	react.SetLLM(mockLLM)

	ctx := context.Background()
	ctx = core.WithExecutionState(ctx)
	inputs := map[string]any{"question": "What is the meaning of life?"}
	outputs, err := react.Process(ctx, inputs)

	assert.NoError(t, err)
	require.NotNil(t, outputs)
	assert.Equal(t, "42", outputs["answer"])
	mockLLM.AssertExpectations(t)
	mockTool.AssertExpectations(t) // This should now only check Metadata, Validate, Execute

	spans := core.CollectSpans(ctx)
	require.Len(t, spans, 4, "Should have four spans without XML parsing")
	assert.Equal(t, "ReAct", spans[0].Operation)
	assert.Equal(t, "Predict (Predict)", spans[1].Operation)
	assert.Equal(t, "executeToolByName", spans[2].Operation)
	assert.Equal(t, "Predict (Predict)", spans[3].Operation)
}

func TestReAct_ProcessWithTrace(t *testing.T) {
	mockLLM := new(testutil.MockLLM)
	mockTool := testutil.NewMockTool("test_tool")
	mockTool.On("Name").Return("test_tool")
	mockTool.On("Description").Return("A test tool for ReAct trace testing")
	mockTool.On("InputSchema").Return(models.InputSchema{
		Type: "object",
		Properties: map[string]models.ParameterSchema{
			"question": {
				Type:        "string",
				Description: "The question to ask the tool",
				Required:    true,
			},
		},
	})
	mockTool.On("Validate", mock.AnythingOfType("map[string]interface {}")).Return(nil)
	expectedArgs := map[string]any{"question": "What is the meaning of life?"}
	mockTool.On("Execute", mock.Anything, expectedArgs).Return(core.ToolResult{Data: "Tool execution result"}, nil)

	resp1 := &core.LLMResponse{Content: `
thought:
I should use the tool

action:
<action><tool_name>test_tool</tool_name><arguments><arg key="question">What is the meaning of life?</arg></arguments></action>
`}
	resp2 := &core.LLMResponse{Content: `
thought:
I have the answer

action:
<action><tool_name>Finish</tool_name></action>

answer:
42
`}

	mockLLM.On("Generate", mock.Anything, mock.AnythingOfType("string"), mock.AnythingOfType("[]core.GenerateOption")).Return(resp1, nil).Once()
	mockLLM.On("Generate", mock.Anything, mock.AnythingOfType("string"), mock.AnythingOfType("[]core.GenerateOption")).Return(resp2, nil).Once()

	registry := tools.NewInMemoryToolRegistry()
	err := registry.Register(mockTool)
	require.NoError(t, err)

	signature := core.NewSignature(
		[]core.InputField{{Name: "question"}},
		[]core.OutputField{{Field: core.NewField("answer")}},
	)
	react := NewReAct(signature, registry, 2)
	react.SetLLM(mockLLM)

	outputs, trace, err := react.ProcessWithTrace(context.Background(), map[string]any{
		"question": "What is the meaning of life?",
	})

	require.NoError(t, err)
	require.NotNil(t, outputs)
	require.NotNil(t, trace)
	assert.Equal(t, "42", outputs["answer"])
	assert.Equal(t, "finish", trace.TerminationCause)
	require.Len(t, trace.Steps, 2)
	assert.Equal(t, "test_tool", trace.Steps[0].Tool)
	assert.Equal(t, expectedArgs, trace.Steps[0].Arguments)
	assert.True(t, trace.Steps[0].Success)
	assert.Contains(t, trace.Steps[0].Observation, "Tool execution result")
	assert.Equal(t, "finish", trace.Steps[1].Tool)
	assert.True(t, trace.Steps[1].Success)
}

func TestReAct_WithErroredTool(t *testing.T) {
	mockLLM := new(testutil.MockLLM)

	resp1 := &core.LLMResponse{Content: `
  thought:
  I should check the weather

  action:
  <action><tool_name>weather_check</tool_name><arguments><arg key="location">nearby</arg></arguments></action>
  `}
	resp2 := &core.LLMResponse{Content: `
  thought:
  I encountered an error, I'll try another approach

  action:
  <action>Finish</action>

  answer:
  I apologize, but I wasn't able to get the weather information due to a technical issue.
  `}

	mockLLM.On("Generate", mock.Anything, mock.AnythingOfType("string"), mock.AnythingOfType("[]core.GenerateOption")).Return(resp1,
		nil).Once()
	mockLLM.On("Generate", mock.Anything, mock.AnythingOfType("string"), mock.AnythingOfType("[]core.GenerateOption")).Return(resp2,
		nil).Once()

	mockWeatherTool := testutil.NewMockTool("weather_check")
	mockWeatherTool.On("Name").Return("weather_check")
	mockWeatherTool.On("Description").Return("A tool to check weather conditions")
	mockWeatherTool.On("InputSchema").Return(models.InputSchema{
		Type: "object",
		Properties: map[string]models.ParameterSchema{
			"location": {
				Type:        "string",
				Description: "The location to check weather for",
				Required:    true,
			},
		},
	})
	mockWeatherTool.On("Validate", mock.AnythingOfType("map[string]interface {}")).Return(nil)
	expectedArgs := map[string]any{"location": "nearby"}
	mockWeatherTool.On("Execute", mock.Anything, expectedArgs).Return(core.ToolResult{}, errors.New(errors.LLMGenerationFailed,
		"weather service down"))

	// Create registry and add mock tool
	registry := tools.NewInMemoryToolRegistry()
	err := registry.Register(mockWeatherTool)
	require.NoError(t, err)

	signature := core.NewSignature(
		[]core.InputField{{Name: "question"}},
		[]core.OutputField{{Field: core.NewField("answer")}},
	)
	react := NewReAct(signature, registry, 5)
	react.SetLLM(mockLLM)

	ctx := context.Background()
	ctx = core.WithExecutionState(ctx)
	inputs := map[string]any{"question": "What's the weather like today?"}
	outputs, err := react.Process(ctx, inputs)

	assert.NoError(t, err)
	require.NotNil(t, outputs)
	answerStr, ok := outputs["answer"].(string)
	assert.True(t, ok)
	assert.Contains(t, answerStr, "technical issue")
	mockLLM.AssertExpectations(t)
	mockWeatherTool.AssertExpectations(t)
}

func TestReAct_MaxIterations(t *testing.T) {
	mockLLM := new(testutil.MockLLM)

	resp1 := &core.LLMResponse{Content: `
  thought:
  I'll check the database first

  action:
  <action><tool_name>database_query</tool_name><arguments><arg key="query">SELECT * FROM
  data</arg></arguments></action>
  `}
	resp2 := &core.LLMResponse{Content: `
  thought:
  Now I need to check the user profile

  action:
  <action><tool_name>user_profile</tool_name><arguments><arg key="user_id">123</arg></arguments></action>
  `}
	// Fallback extraction response (when max iterations reached without Finish)
	extractResp := &core.LLMResponse{Content: `
  <response>
    <rationale>Based on the trajectory, the database query returned results and the user profile was retrieved.</rationale>
    <answer>Analysis complete: Database results and user profile data were retrieved successfully.</answer>
  </response>
  `}

	mockLLM.On("Generate", mock.Anything, mock.AnythingOfType("string"), mock.AnythingOfType("[]core.GenerateOption")).Return(resp1,
		nil).Once()
	mockLLM.On("Generate", mock.Anything, mock.AnythingOfType("string"), mock.AnythingOfType("[]core.GenerateOption")).Return(resp2,
		nil).Once()
	// Third call is for fallback extraction
	mockLLM.On("Generate", mock.Anything, mock.AnythingOfType("string"), mock.AnythingOfType("[]core.GenerateOption")).Return(extractResp,
		nil).Once()

	dbTool := testutil.NewMockTool("database_query")
	dbTool.On("Name").Return("database_query")
	dbTool.On("Description").Return("A tool to query the database")
	dbTool.On("InputSchema").Return(models.InputSchema{
		Type: "object",
		Properties: map[string]models.ParameterSchema{
			"query": {
				Type:        "string",
				Description: "SQL query to execute",
				Required:    true,
			},
		},
	})
	dbTool.On("Validate", mock.AnythingOfType("map[string]interface {}")).Return(nil)
	dbExpectedArgs := map[string]any{"query": "SELECT * FROM\ndata"}
	dbTool.On("Execute", mock.Anything, dbExpectedArgs).Return(core.ToolResult{Data: "Database results"}, nil)

	profileTool := testutil.NewMockTool("user_profile")
	profileTool.On("Name").Return("user_profile")
	profileTool.On("Description").Return("A tool to get user profile information")
	profileTool.On("InputSchema").Return(models.InputSchema{
		Type: "object",
		Properties: map[string]models.ParameterSchema{
			"user_id": {
				Type:        "string",
				Description: "The user ID to look up",
				Required:    true,
			},
		},
	})
	profileTool.On("Validate", mock.AnythingOfType("map[string]interface {}")).Return(nil)
	profileExpectedArgs := map[string]any{"user_id": "123"}
	profileTool.On("Execute", mock.Anything, profileExpectedArgs).Return(core.ToolResult{Data: "User profile data"}, nil)

	// Create registry and add mock tools
	registry := tools.NewInMemoryToolRegistry()
	err := registry.Register(dbTool)
	require.NoError(t, err)
	err = registry.Register(profileTool)
	require.NoError(t, err)

	signature := core.NewSignature(
		[]core.InputField{{Name: "question"}},
		[]core.OutputField{{Field: core.NewField("answer")}},
	)
	react := NewReAct(signature, registry, 2)
	react.SetLLM(mockLLM)

	ctx := context.Background()
	ctx = core.WithExecutionState(ctx)
	inputs := map[string]any{"question": "Analyze this user data"}
	outputs, err := react.Process(ctx, inputs)

	// With fallback extraction, max iterations no longer returns an error
	// Instead, it extracts an answer from the accumulated trajectory
	assert.NoError(t, err)
	assert.NotNil(t, outputs)
	assert.Contains(t, outputs["answer"], "Analysis complete")
	mockLLM.AssertExpectations(t)
	dbTool.AssertExpectations(t)
	profileTool.AssertExpectations(t)
}

func TestReAct_InvalidAction(t *testing.T) {
	mockLLM := new(testutil.MockLLM)

	resp1 := &core.LLMResponse{Content: `
  thought:
  I need to check something

  action:
  <action><tool_name>some_tool</tool_name><arguments><arg key="p1">val1</arg</arguments></action>
  `} // Malformed XML
	resp2 := &core.LLMResponse{Content: `
  thought:
  The previous action was invalid. I will stop.

  action:
  <action>Finish</action>

  answer:
  Failed due to invalid action format.
  `}

	mockLLM.On("Generate", mock.Anything, mock.AnythingOfType("string"), mock.AnythingOfType("[]core.GenerateOption")).Return(resp1,
		nil).Once()
	mockLLM.On("Generate", mock.Anything, mock.AnythingOfType("string"), mock.AnythingOfType("[]core.GenerateOption")).Return(resp2,
		nil).Once()

	// Create registry, but don't add the 'unknown_tool'
	registry := tools.NewInMemoryToolRegistry()

	signature := core.NewSignature(
		[]core.InputField{{Name: "question"}},
		[]core.OutputField{{Field: core.NewField("answer")}},
	)
	react := NewReAct(signature, registry, 5)
	react.SetLLM(mockLLM)

	ctx := context.Background()
	ctx = core.WithExecutionState(ctx)
	inputs := map[string]any{"question": "What's the weather like today?"}
	outputs, err := react.Process(ctx, inputs)

	assert.NoError(t, err)
	require.NotNil(t, outputs)
	assert.Contains(t, outputs["answer"], "Failed due to invalid action format")
	mockLLM.AssertExpectations(t)
}

func TestReAct_NoRegistry(t *testing.T) {
	r := NewReAct(qaSignature("answer"), nil, 2)
	r.SetLLM(newReplyLLM(t,
		"thought: Check calendar\naction: <action><tool_name>calendar_check</tool_name></action>",
		"thought: Unavailable\naction: <action><tool_name>Finish</tool_name></action>\nanswer: Cannot check calendar.",
	))
	out, trace, err := r.ProcessWithTrace(t.Context(), map[string]any{"question": "Plans today?"})
	require.NoError(t, err)
	require.Len(t, trace.Steps, 2)
	assert.Contains(t, trace.Steps[0].Error, "calendar_check")
	assert.Contains(t, trace.Steps[0].Observation, trace.Steps[0].Error)
	assert.Equal(t, "finish", trace.TerminationCause)
	assert.Equal(t, "Cannot check calendar.", out["answer"])
}

func TestReAct_NoMatchingTool(t *testing.T) {
	mockLLM := new(testutil.MockLLM)

	resp := &core.LLMResponse{Content: `
  thought:
  I'll check the calendar

  action:
  <action><tool_name>calendar_check</tool_name><arguments></arguments></action>
  `}
	resp2 := &core.LLMResponse{Content: `
  thought:
  Okay, that tool wasn't available. I'll finish.

  action:
  <action>Finish</action>

  answer:
  Could not check calendar.
  `}

	mockLLM.On("Generate", mock.Anything, mock.AnythingOfType("string"), mock.AnythingOfType("[]core.GenerateOption")).Return(resp,
		nil).Once()
	mockLLM.On("Generate", mock.Anything, mock.AnythingOfType("string"), mock.AnythingOfType("[]core.GenerateOption")).Return(resp2,
		nil).Once()

	weatherTool := testutil.NewMockTool("weather_check")
	// Remove unused variable declaration for weatherSchema
	weatherTool.On("Name").Return("weather_check")
	weatherTool.On("Metadata").Return(&core.ToolMetadata{
		Name: "weather_check", Description: "Check weather", InputSchema: models.InputSchema{ /*...*/ }, Capabilities: []string{"weather"},
	})

	// Create registry, but don't add the 'unknown_tool'
	registry := tools.NewInMemoryToolRegistry()

	signature := core.NewSignature(
		[]core.InputField{{Name: "question"}},
		[]core.OutputField{{Field: core.NewField("answer")}},
	)
	react := NewReAct(signature, registry, 5)
	react.SetLLM(mockLLM)

	ctx := context.Background()
	ctx = core.WithExecutionState(ctx)
	inputs := map[string]any{"question": "What's on my calendar today?"}
	outputs, err := react.Process(ctx, inputs)

	assert.NoError(t, err)
	require.NotNil(t, outputs)
	assert.Contains(t, outputs["answer"], "Could not check calendar")
	mockLLM.AssertExpectations(t)
}

func TestReAct_ToolValidationError(t *testing.T) {
	mockLLM := new(testutil.MockLLM)

	mockValidationTool := testutil.NewMockTool("weather_check")
	mockValidationTool.On("Name").Return("weather_check")
	mockValidationTool.On("Description").Return("A weather checking tool")
	mockValidationTool.On("InputSchema").Return(models.InputSchema{
		Type: "object",
		Properties: map[string]models.ParameterSchema{
			"location": {
				Type:        "string",
				Description: "Location to check weather for",
				Required:    true,
			},
		},
	})
	// Removed commented-out Metadata expectation
	// Add Validate expectation before register
	mockValidationTool.On("Validate", mock.AnythingOfType("map[string]interface {}")).Return(errors.New(errors.ValidationFailed, "validation error"))

	// Create registry and add mock tool
	registry := tools.NewInMemoryToolRegistry()
	err := registry.Register(mockValidationTool)
	require.NoError(t, err)

	signature := core.NewSignature(
		[]core.InputField{{Name: "data"}},
		[]core.OutputField{{Field: core.NewField("status")}},
	)
	react := NewReAct(signature, registry, 5)
	react.SetLLM(mockLLM)

	resp1 := &core.LLMResponse{Content: `thought: I need the weather

  action:
  <action><tool_name>weather_check</tool_name><arguments><arg key="location">invalid-location</arg></arguments></action>
  `}
	resp2 := &core.LLMResponse{Content: `thought: Validation failed, cannot proceed.

  action:
  <action>Finish</action>

  answer:
  Failed due to validation error.
  `}

	mockLLM.On("Generate", mock.Anything, mock.AnythingOfType("string"), mock.AnythingOfType("[]core.GenerateOption")).Return(resp1,
		nil).Once()
	mockLLM.On("Generate", mock.Anything, mock.AnythingOfType("string"), mock.AnythingOfType("[]core.GenerateOption")).Return(resp2,
		nil).Once()

	// Ensure no mockValidationTool.On(...) calls happen after Register

	ctx := context.Background()
	ctx = core.WithExecutionState(ctx)
	inputs := map[string]any{"data": "What is the weather like?"}
	outputs, err := react.Process(ctx, inputs)

	assert.NoError(t, err)
	require.NotNil(t, outputs)
	assert.Contains(t, outputs["answer"], "Failed due to validation error")
	mockLLM.AssertExpectations(t)
	mockValidationTool.AssertExpectations(t)
}

func TestReAct_Clone(t *testing.T) {
	signature := core.NewSignature(
		[]core.InputField{{Name: "question"}},
		[]core.OutputField{{Field: core.NewField("answer")}},
	)
	mockTool := testutil.NewMockTool("test_tool")
	mockTool.On("Name").Return("test_tool")
	mockTool.On("Description").Return("A test tool for cloning")
	mockTool.On("InputSchema").Return(models.InputSchema{
		Type: "object",
		Properties: map[string]models.ParameterSchema{
			"input": {
				Type:        "string",
				Description: "Test input parameter",
				Required:    false,
			},
		},
	})
	mockTool.On("Metadata").Return(&core.ToolMetadata{Name: "test_tool"})
	// Create registry for original
	registry := tools.NewInMemoryToolRegistry()
	err := registry.Register(mockTool)
	require.NoError(t, err)
	originalReact := NewReAct(signature, registry, 5)
	clonedModule := originalReact.Clone()
	clonedReact, ok := clonedModule.(*ReAct)

	assert.True(t, ok)
	assert.Equal(t, originalReact.MaxIters, clonedReact.MaxIters)
	// Assert based on registry content
	originalTools := originalReact.Registry.List()
	clonedTools := clonedReact.Registry.List()
	assert.Equal(t, len(originalTools), len(clonedTools))
	// Check if tool name exists in the cloned list
	found := false
	for _, tool := range clonedTools {
		if tool.Metadata().Name == "test_tool" {
			found = true
			break
		}
	}
	assert.True(t, found, "Tool 'test_tool' not found in cloned registry")
	assert.NotSame(t, originalReact.Predict, clonedReact.Predict)
	// Removed commented-out assert.Same check
}

func TestReAct_WithDefaultOptions(t *testing.T) {
	signature := core.NewSignature(
		[]core.InputField{{Name: "question"}},
		[]core.OutputField{{Field: core.NewField("answer")}},
	)
	// Create empty registry
	emptyRegistry := tools.NewInMemoryToolRegistry()
	reactModule := NewReAct(signature, emptyRegistry, 5)
	result := reactModule.WithDefaultOptions(
		core.WithGenerateOptions(core.WithTemperature(0.7), core.WithMaxTokens(2000)),
	)
	assert.Same(t, reactModule, result)
}

func TestReAct_FormatToolResult(t *testing.T) {
	testCases := []struct {
		name     string
		input    core.ToolResult
		expected string
	}{
		{name: "String data", input: core.ToolResult{Data: "This is the result data"}, expected: "Observation:\nThis is the result data"},
		{name: "JSON byte slice data", input: core.ToolResult{Data: []byte(`{"key": "value", "number": 123}`)}, expected: "Observation:\n{\n  \"key\": \"value\",\n  \"number\": 123\n}"},
		{name: "Non-JSON byte slice data", input: core.ToolResult{Data: []byte("Just plain text")}, expected: "Observation:\nJust plain text"},

		{name: "Struct data", input: core.ToolResult{Data: struct {
			Name string `json:"name"`
			Age  int    `json:"age"`
		}{Name: "Test", Age: 30}}, expected: "Observation:\n{\n  \"name\": \"Test\",\n  \"age\": 30\n}"},
		{name: "Nil data", input: core.ToolResult{Data: nil}, expected: "Observation:\n<empty result>"},
		{name: "Long data truncated", input: core.ToolResult{Data: string(make([]byte, 2100))}, expected: "Observation:\n" + string(make([]byte, 1971)) + "\n... (truncated)"},
	}
	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			observation := formatToolResult(tc.input)
			assert.Equal(t, tc.expected, observation)
		})
	}
}

func TestReAct_WithXMLInterceptors(t *testing.T) {
	mockLLM := new(testutil.MockLLM)
	mockTool := testutil.NewMockTool("weather_tool")
	mockTool.On("Name").Return("weather_tool")
	mockTool.On("Description").Return("A weather tool with XML parsing")
	mockTool.On("InputSchema").Return(models.InputSchema{
		Type: "object",
		Properties: map[string]models.ParameterSchema{
			"location": {
				Type:        "string",
				Description: "The location to check weather for",
				Required:    true,
			},
		},
	})
	mockTool.On("Validate", mock.AnythingOfType("map[string]interface {}")).Return(nil)
	expectedArgs := map[string]any{"location": "New York"}
	mockTool.On("Execute", mock.Anything, expectedArgs).Return(
		core.ToolResult{Data: "Sunny, 75°F"}, nil,
	)

	resp1 := &core.LLMResponse{Content: `
thought:
I need to check the weather

action:
<action><tool_name>weather_tool</tool_name><arguments><arg key="location">New York</arg></arguments></action>
`}
	resp2 := &core.LLMResponse{Content: `
thought:
I have the weather information

action:
<action><tool_name>Finish</tool_name></action>

answer:
The weather in New York is sunny, 75°F
`}

	mockLLM.On("Generate", mock.Anything, mock.AnythingOfType("string"), mock.AnythingOfType("[]core.GenerateOption")).Return(resp1, nil).Once()
	mockLLM.On("Generate", mock.Anything, mock.AnythingOfType("string"), mock.AnythingOfType("[]core.GenerateOption")).Return(resp2, nil).Once()

	// Create registry and add mock tool
	registry := tools.NewInMemoryToolRegistry()
	err := registry.Register(mockTool)
	require.NoError(t, err)

	signature := core.NewSignature(
		[]core.InputField{{Name: "question"}},
		[]core.OutputField{{Field: core.NewField("answer")}},
	)

	// Create ReAct with XML interceptor configuration
	react := NewReAct(signature, registry, 2)
	xmlConfig := interceptors.DefaultXMLConfig().
		WithMaxSize(1024).
		WithStrictParsing(true).
		WithFallback(true)
	react.WithXMLParsing(xmlConfig)
	react.SetLLM(mockLLM)

	ctx := context.Background()
	ctx = core.WithExecutionState(ctx)
	inputs := map[string]any{"question": "What's the weather in New York?"}
	outputs, err := react.Process(ctx, inputs)

	assert.NoError(t, err)
	require.NotNil(t, outputs)
	assert.Contains(t, outputs["answer"], "sunny")
	mockLLM.AssertExpectations(t)
	mockTool.AssertExpectations(t)
}

func TestReAct_XMLInterceptors_InvalidAction(t *testing.T) {
	mockLLM := new(testutil.MockLLM)

	// Response with malformed XML that should trigger interceptor error handling
	resp1 := &core.LLMResponse{Content: `
thought:
I need to do something

action:
<action><tool_name>some_tool</tool_name><arguments><arg key="param">value</arg></arguments>
`} // Missing closing action tag
	resp2 := &core.LLMResponse{Content: `
thought:
The previous action failed, I'll finish

action:
<action><tool_name>Finish</tool_name></action>

answer:
Failed due to malformed action
`}

	mockLLM.On("Generate", mock.Anything, mock.AnythingOfType("string"), mock.AnythingOfType("[]core.GenerateOption")).Return(resp1, nil).Once()
	mockLLM.On("Generate", mock.Anything, mock.AnythingOfType("string"), mock.AnythingOfType("[]core.GenerateOption")).Return(resp2, nil).Once()

	// Create empty registry
	registry := tools.NewInMemoryToolRegistry()

	signature := core.NewSignature(
		[]core.InputField{{Name: "question"}},
		[]core.OutputField{{Field: core.NewField("answer")}},
	)

	// Create ReAct with XML interceptor configuration that has strict validation
	react := NewReAct(signature, registry, 3)
	xmlConfig := interceptors.DefaultXMLConfig().
		WithStrictParsing(true).
		WithFallback(false). // No fallback to test error handling
		WithValidation(true)
	react.WithXMLParsing(xmlConfig)
	react.SetLLM(mockLLM)

	ctx := context.Background()
	ctx = core.WithExecutionState(ctx)
	inputs := map[string]any{"question": "Test malformed XML handling"}
	outputs, err := react.Process(ctx, inputs)

	assert.NoError(t, err)
	require.NotNil(t, outputs)
	assert.Contains(t, outputs["answer"], "Failed")
	mockLLM.AssertExpectations(t)
}

func TestReAct_XMLInterceptors_SizeLimit(t *testing.T) {
	mockLLM := new(testutil.MockLLM)

	// Create a very large action string that exceeds size limit
	largeAction := "<action><tool_name>test_tool</tool_name><arguments><arg key=\"data\">" +
		string(make([]byte, 2000)) + // 2KB of data
		"</arg></arguments></action>"

	resp1 := &core.LLMResponse{Content: `
thought:
I need to send large data

action:
` + largeAction}
	resp2 := &core.LLMResponse{Content: `
thought:
The action was too large, I'll finish

action:
<action><tool_name>Finish</tool_name></action>

answer:
Action size exceeded limit
`}

	mockLLM.On("Generate", mock.Anything, mock.AnythingOfType("string"), mock.AnythingOfType("[]core.GenerateOption")).Return(resp1, nil).Once()
	mockLLM.On("Generate", mock.Anything, mock.AnythingOfType("string"), mock.AnythingOfType("[]core.GenerateOption")).Return(resp2, nil).Once()

	// Create empty registry
	registry := tools.NewInMemoryToolRegistry()

	signature := core.NewSignature(
		[]core.InputField{{Name: "question"}},
		[]core.OutputField{{Field: core.NewField("answer")}},
	)

	// Create ReAct with small size limit
	react := NewReAct(signature, registry, 3)
	xmlConfig := interceptors.DefaultXMLConfig().
		WithMaxSize(1024). // 1KB limit
		WithStrictParsing(true)
	react.WithXMLParsing(xmlConfig)
	react.SetLLM(mockLLM)

	ctx := context.Background()
	ctx = core.WithExecutionState(ctx)
	inputs := map[string]any{"question": "Test size limit"}
	outputs, err := react.Process(ctx, inputs)

	assert.NoError(t, err)
	require.NotNil(t, outputs)
	assert.Contains(t, outputs["answer"], "exceeded limit")
	mockLLM.AssertExpectations(t)
}

func TestReAct_BackwardCompatibility(t *testing.T) {
	// This test ensures that ReAct without XML interceptors still works exactly as before
	mockLLM := new(testutil.MockLLM)
	mockTool := testutil.NewMockTool("test_tool")
	mockTool.On("Name").Return("test_tool")
	mockTool.On("Description").Return("A test tool for backward compatibility")
	mockTool.On("InputSchema").Return(models.InputSchema{
		Type: "object",
		Properties: map[string]models.ParameterSchema{
			"query": {
				Type:        "string",
				Description: "The query parameter",
				Required:    true,
			},
		},
	})
	mockTool.On("Validate", mock.AnythingOfType("map[string]interface {}")).Return(nil)
	expectedArgs := map[string]any{"query": "test query"}
	mockTool.On("Execute", mock.Anything, expectedArgs).Return(
		core.ToolResult{Data: "Backward compatibility works"}, nil,
	)

	resp1 := &core.LLMResponse{Content: `
thought:
I should use the tool

action:
<action><tool_name>test_tool</tool_name><arguments><arg key="query">test query</arg></arguments></action>
`}
	resp2 := &core.LLMResponse{Content: `
thought:
I have the result

action:
<action><tool_name>Finish</tool_name></action>

answer:
Success
`}

	mockLLM.On("Generate", mock.Anything, mock.AnythingOfType("string"), mock.AnythingOfType("[]core.GenerateOption")).Return(resp1, nil).Once()
	mockLLM.On("Generate", mock.Anything, mock.AnythingOfType("string"), mock.AnythingOfType("[]core.GenerateOption")).Return(resp2, nil).Once()

	// Create registry and add mock tool
	registry := tools.NewInMemoryToolRegistry()
	err := registry.Register(mockTool)
	require.NoError(t, err)

	signature := core.NewSignature(
		[]core.InputField{{Name: "question"}},
		[]core.OutputField{{Field: core.NewField("answer")}},
	)

	// Create ReAct WITHOUT XML interceptors (should use hardcoded parsing)
	react := NewReAct(signature, registry, 2)
	// Intentionally NOT calling WithXMLParsing
	react.SetLLM(mockLLM)

	ctx := context.Background()
	ctx = core.WithExecutionState(ctx)
	inputs := map[string]any{"question": "Test backward compatibility"}
	outputs, err := react.Process(ctx, inputs)

	assert.NoError(t, err)
	require.NotNil(t, outputs)
	assert.Equal(t, "Success", outputs["answer"])
	mockLLM.AssertExpectations(t)
	mockTool.AssertExpectations(t)
}

func TestReAct_MissingActionFallbackExtraction(t *testing.T) {
	// This test covers the scenario where the LLM provides thought but no action
	// on the final iteration, which previously would fail with "max iterations reached"
	// but now uses fallback extraction to produce an answer from the trajectory.
	mockLLM := new(testutil.MockLLM)

	// Iteration 1: Valid thought + action
	resp1 := &core.LLMResponse{Content: `
thought:
I need to search for information about the topic.

action:
<action><tool_name>search_tool</tool_name><arguments><arg key="query">dspy-go optimization</arg></arguments></action>
`}

	// Iteration 2: LLM provides thought but MISSING action (the bug scenario)
	resp2 := &core.LLMResponse{Content: `
thought:
The user is asking about prompt optimization using dspy-go.
I have already found relevant information in the search results.
To answer the question, I need to explain:
1. How to instantiate an optimizer
2. What parameters are important
My next step would be to provide a detailed explanation...
`} // Note: NO action field!

	// Fallback extraction response
	extractResp := &core.LLMResponse{Content: `
<response>
  <rationale>Based on the trajectory, I found information about dspy-go optimization from the search results.</rationale>
  <answer>To implement prompt optimization with dspy-go, use the COPRO optimizer with your program and training data.</answer>
</response>
`}

	mockLLM.On("Generate", mock.Anything, mock.AnythingOfType("string"), mock.AnythingOfType("[]core.GenerateOption")).Return(resp1, nil).Once()
	mockLLM.On("Generate", mock.Anything, mock.AnythingOfType("string"), mock.AnythingOfType("[]core.GenerateOption")).Return(resp2, nil).Once()
	mockLLM.On("Generate", mock.Anything, mock.AnythingOfType("string"), mock.AnythingOfType("[]core.GenerateOption")).Return(extractResp, nil).Once()

	searchTool := testutil.NewMockTool("search_tool")
	searchTool.On("Name").Return("search_tool")
	searchTool.On("Description").Return("A tool to search for information")
	searchTool.On("InputSchema").Return(models.InputSchema{
		Type: "object",
		Properties: map[string]models.ParameterSchema{
			"query": {
				Type:        "string",
				Description: "The search query",
				Required:    true,
			},
		},
	})
	searchTool.On("Validate", mock.AnythingOfType("map[string]interface {}")).Return(nil)
	searchTool.On("Execute", mock.Anything, map[string]any{"query": "dspy-go optimization"}).Return(
		core.ToolResult{Data: "Found: COPRO optimizer documentation..."}, nil,
	)

	registry := tools.NewInMemoryToolRegistry()
	err := registry.Register(searchTool)
	require.NoError(t, err)

	signature := core.NewSignature(
		[]core.InputField{{Name: "question"}},
		[]core.OutputField{{Field: core.NewField("answer")}},
	)

	react := NewReAct(signature, registry, 2) // MaxIters = 2
	react.SetLLM(mockLLM)

	ctx := context.Background()
	ctx = core.WithExecutionState(ctx)
	inputs := map[string]any{"question": "How do I implement prompt optimization with dspy-go?"}
	outputs, err := react.Process(ctx, inputs)

	// Previously this would fail with "max iterations reached"
	// Now it should succeed via fallback extraction
	assert.NoError(t, err)
	require.NotNil(t, outputs)
	assert.Contains(t, outputs["answer"], "COPRO optimizer")
	mockLLM.AssertExpectations(t)
	searchTool.AssertExpectations(t)
}

func TestReAct_FallbackExtractionFailure(t *testing.T) {
	// Test that errors in fallback extraction are properly propagated
	mockLLM := new(testutil.MockLLM)

	resp1 := &core.LLMResponse{Content: `
thought:
I need to check something.

action:
<action><tool_name>test_tool</tool_name><arguments><arg key="input">test</arg></arguments></action>
`}

	mockLLM.On("Generate", mock.Anything, mock.AnythingOfType("string"), mock.AnythingOfType("[]core.GenerateOption")).Return(resp1, nil).Once()
	// Fallback extraction fails
	mockLLM.On("Generate", mock.Anything, mock.AnythingOfType("string"), mock.AnythingOfType("[]core.GenerateOption")).Return(
		nil, fmt.Errorf("LLM service unavailable"),
	).Once()
	mockLLM.On("ModelID").Return("test-model")

	testTool := testutil.NewMockTool("test_tool")
	testTool.On("Name").Return("test_tool")
	testTool.On("Description").Return("A test tool")
	testTool.On("InputSchema").Return(models.InputSchema{
		Type: "object",
		Properties: map[string]models.ParameterSchema{
			"input": {
				Type:        "string",
				Description: "Test input",
				Required:    true,
			},
		},
	})
	testTool.On("Validate", mock.AnythingOfType("map[string]interface {}")).Return(nil)
	testTool.On("Execute", mock.Anything, map[string]any{"input": "test"}).Return(
		core.ToolResult{Data: "Test result"}, nil,
	)

	registry := tools.NewInMemoryToolRegistry()
	err := registry.Register(testTool)
	require.NoError(t, err)

	signature := core.NewSignature(
		[]core.InputField{{Name: "question"}},
		[]core.OutputField{{Field: core.NewField("answer")}},
	)

	react := NewReAct(signature, registry, 1) // MaxIters = 1, will trigger fallback
	react.SetLLM(mockLLM)

	ctx := context.Background()
	ctx = core.WithExecutionState(ctx)
	inputs := map[string]any{"question": "Test question"}
	outputs, err := react.Process(ctx, inputs)

	// Should return error from fallback extraction
	assert.Error(t, err)
	assert.Nil(t, outputs)
	assert.Contains(t, err.Error(), "fallback extraction failed")
	mockLLM.AssertExpectations(t)
	testTool.AssertExpectations(t)
}

// TestExtractFirstActionBlock tests the extraction of the first action block
// from LLM responses that may contain multiple simulated thought/action/observation cycles.
func TestExtractFirstActionBlock(t *testing.T) {
	tests := []struct {
		name     string
		input    string
		expected string
	}{
		{
			name:     "Single action block",
			input:    `<action><tool_name>search</tool_name><arguments><arg key="query">test</arg></arguments></action>`,
			expected: `<action><tool_name>search</tool_name><arguments><arg key="query">test</arg></arguments></action>`,
		},
		{
			name: "Multiple action blocks - extract first only",
			input: `<action><tool_name>search</tool_name><arguments><arg key="query">test</arg></arguments></action>

## observation:
Some hallucinated result

## thought:
Let me try another action

<action><tool_name>read_file</tool_name><arguments><arg key="path">main.go</arg></arguments></action>`,
			expected: `<action><tool_name>search</tool_name><arguments><arg key="query">test</arg></arguments></action>`,
		},
		{
			name: "Action followed by hallucinated Observation:",
			input: `<action><tool_name>Finish</tool_name></action>

Observation:
The answer is 42`,
			expected: `<action><tool_name>Finish</tool_name></action>`,
		},
		{
			name: "Multiple actions with lowercase observation marker",
			input: `<action><tool_name>tool1</tool_name></action>

## observation:
result1

<action><tool_name>tool2</tool_name></action>

## observation:
result2

<action><tool_name>Finish</tool_name></action>`,
			expected: `<action><tool_name>tool1</tool_name></action>`,
		},
		{
			name:     "Simple finish command",
			input:    "finish",
			expected: "finish",
		},
		{
			name:     "No action tag - return as-is",
			input:    "Just some text without action",
			expected: "Just some text without action",
		},
		{
			name: "Action with text before it",
			input: `Some preamble text

<action><tool_name>test</tool_name></action>

More text after`,
			expected: `<action><tool_name>test</tool_name></action>`,
		},
		{
			name: "Simulated full ReAct cycle with multiple iterations",
			input: `## thought:
I need to find the main entry point of the application.

## action:
<action>
<tool_name>search_files</tool_name>
<arguments><arg key="pattern">*.go</arg></arguments>
</action>

## observation:
cmd/app/main.go
cmd/cli/main.go
pkg/core/module.go

## thought:
I found several Go files. Let me read the main.go file.

## action:
<action>
<tool_name>read_file</tool_name>
<arguments><arg key="file_path">cmd/app/main.go</arg></arguments>
</action>

## observation:
package main

func main() {
    // Application entry point
}

## action:
<action>
<tool_name>Finish</tool_name>
</action>`,
			expected: `<action>
<tool_name>search_files</tool_name>
<arguments><arg key="pattern">*.go</arg></arguments>
</action>`,
		},
		{
			name:     "Action without closing tag - return from start",
			input:    `<action><tool_name>incomplete`,
			expected: `<action><tool_name>incomplete`,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			result := extractFirstActionBlock(tc.input)
			assert.Equal(t, tc.expected, result)
		})
	}
}

// TestReAct_MultiActionSimulation tests that the ReAct module correctly handles
// LLM responses containing multiple simulated thought/action/observation cycles.
func TestReAct_MultiActionSimulation(t *testing.T) {
	mockLLM := new(testutil.MockLLM)
	mockTool := testutil.NewMockTool("search_tool")
	mockTool.On("Name").Return("search_tool")
	mockTool.On("Description").Return("A search tool")
	mockTool.On("InputSchema").Return(models.InputSchema{
		Type: "object",
		Properties: map[string]models.ParameterSchema{
			"query": {
				Type:        "string",
				Description: "Search query",
				Required:    true,
			},
		},
	})
	mockTool.On("Validate", mock.AnythingOfType("map[string]interface {}")).Return(nil)
	mockTool.On("Execute", mock.Anything, map[string]any{"query": "main function"}).Return(
		core.ToolResult{Data: "Found: cmd/main.go"}, nil,
	)

	// Simulate LLM outputting multiple cycles in one response
	// The fix should extract only the FIRST action
	resp1 := &core.LLMResponse{Content: `
thought:
I need to search for the main function

action:
<action><tool_name>search_tool</tool_name><arguments><arg key="query">main function</arg></arguments></action>

## observation:
Found: cmd/main.go
pkg/main.go

## thought:
I found the files, let me finish

## action:
<action><tool_name>Finish</tool_name></action>
`}

	// After real observation, LLM should finish
	resp2 := &core.LLMResponse{Content: `
thought:
I found the main function location

action:
<action><tool_name>Finish</tool_name></action>

answer:
The main function is in cmd/main.go
`}

	mockLLM.On("Generate", mock.Anything, mock.Anything, mock.Anything).Return(resp1, nil).Once()
	mockLLM.On("Generate", mock.Anything, mock.Anything, mock.Anything).Return(resp2, nil).Once()

	registry := tools.NewInMemoryToolRegistry()
	err := registry.Register(mockTool)
	require.NoError(t, err)

	signature := core.NewSignature(
		[]core.InputField{{Name: "question"}},
		[]core.OutputField{{Field: core.NewField("answer")}},
	)

	react := NewReAct(signature, registry, 5)
	react.SetLLM(mockLLM)

	ctx := context.Background()
	ctx = core.WithExecutionState(ctx)
	inputs := map[string]any{"question": "Where is the main function?"}
	outputs, err := react.Process(ctx, inputs)

	// Should succeed - the first action (search_tool) is extracted and executed,
	// then the second response with Finish completes the loop
	assert.NoError(t, err)
	assert.NotNil(t, outputs)

	mockLLM.AssertExpectations(t)
	mockTool.AssertExpectations(t)
}

// TestReAct_ConversationContextInSignature verifies that conversation_context
// is declared as an input field in the signature, preventing the LLM from
// losing history between iterations (regression test for issue #198).
func TestReAct_ConversationContextInSignature(t *testing.T) {
	registry := tools.NewInMemoryToolRegistry()
	signature := core.NewSignature(
		[]core.InputField{{Name: "question"}},
		[]core.OutputField{{Field: core.NewField("answer")}},
	)
	react := NewReAct(signature, registry, 3)

	// Get the modified signature via appendReActFields
	modifiedSig := react.appendReActFields(signature)

	// Verify conversation_context is in the input fields
	found := false
	for _, input := range modifiedSig.Inputs {
		if input.Name == "conversation_context" {
			found = true
			assert.NotEmpty(t, input.Description, "conversation_context should have a description")
			break
		}
	}
	assert.True(t, found, "conversation_context must be declared as an input field to prevent history loss")
}

// TestReAct_ConversationContextPassedToLLM verifies that the LLM receives
// conversation history from previous iterations (regression test for issue #198).
func TestReAct_ConversationContextPassedToLLM(t *testing.T) {
	mockLLM := new(testutil.MockLLM)

	mockTool := testutil.NewMockTool("search_tool")
	mockTool.On("Name").Return("search_tool")
	mockTool.On("Description").Return("A search tool")
	mockTool.On("InputSchema").Return(models.InputSchema{
		Type:       "object",
		Properties: map[string]models.ParameterSchema{},
	})
	mockTool.On("Validate", mock.Anything).Return(nil)
	mockTool.On("Execute", mock.Anything, mock.Anything).Return(
		core.ToolResult{Data: "Search result: found data"}, nil,
	)

	// Track prompts sent to LLM
	var capturedPrompts []string

	resp1 := &core.LLMResponse{Content: `
thought: I need to search first
action: <action><tool_name>search_tool</tool_name><arguments></arguments></action>
`}
	resp2 := &core.LLMResponse{Content: `
thought: I have the answer from the search
action: <action><tool_name>Finish</tool_name></action>
answer: The answer based on search
`}

	mockLLM.On("Generate", mock.Anything, mock.AnythingOfType("string"), mock.AnythingOfType("[]core.GenerateOption")).
		Run(func(args mock.Arguments) {
			prompt := args.Get(1).(string)
			capturedPrompts = append(capturedPrompts, prompt)
		}).Return(resp1, nil).Once()

	mockLLM.On("Generate", mock.Anything, mock.AnythingOfType("string"), mock.AnythingOfType("[]core.GenerateOption")).
		Run(func(args mock.Arguments) {
			prompt := args.Get(1).(string)
			capturedPrompts = append(capturedPrompts, prompt)
		}).Return(resp2, nil).Once()

	registry := tools.NewInMemoryToolRegistry()
	err := registry.Register(mockTool)
	require.NoError(t, err)

	signature := core.NewSignature(
		[]core.InputField{{Name: "question"}},
		[]core.OutputField{{Field: core.NewField("answer")}},
	)
	react := NewReAct(signature, registry, 5)
	react.SetLLM(mockLLM)
	react.Predict.SetSignature(signature.WithInstruction("Use the search results."))

	ctx, calls := predtrace.Collect(core.WithExecutionState(t.Context()), map[core.Module]string{react.Predict: "agent"})
	_, err = react.Process(ctx, map[string]any{"question": "Find the data"})
	require.NoError(t, err)

	// The second prompt should contain conversation history from iteration 1
	require.Len(t, capturedPrompts, 2, "Should have captured 2 prompts")
	observed := calls()
	require.Len(t, observed, 2)
	for i, prompt := range capturedPrompts {
		assert.Equal(t, "agent", observed[i].Name)
		assert.Contains(t, prompt, "CRITICAL REASONING RULES")
		assert.Contains(t, prompt, "Use the search results.")
	}
	assert.Equal(t, "Use the search results.", react.Predict.GetSignature().Instruction)

	// First prompt should NOT have conversation history (first iteration)
	assert.NotContains(t, capturedPrompts[0], "Iteration 1:", "First prompt should not have iteration history yet")

	// Second prompt MUST contain the history from iteration 1
	assert.Contains(t, capturedPrompts[1], "Iteration 1", "Second prompt must contain iteration 1 history")
	assert.Contains(t, capturedPrompts[1], "search_tool", "Second prompt must contain previous action")
	assert.Contains(t, capturedPrompts[1], "Search result", "Second prompt must contain previous observation")
}
