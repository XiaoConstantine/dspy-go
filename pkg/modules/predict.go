package modules

import (
	"context"
	"encoding/json"
	stderrors "errors"
	"fmt"
	"maps"
	"slices"
	"strings"

	"github.com/XiaoConstantine/dspy-go/pkg/adapters"
	"github.com/XiaoConstantine/dspy-go/pkg/core"
	"github.com/XiaoConstantine/dspy-go/pkg/interceptors"
	"github.com/XiaoConstantine/dspy-go/pkg/internal/predtrace"
	"github.com/XiaoConstantine/dspy-go/pkg/internal/rollout"
	"github.com/XiaoConstantine/dspy-go/pkg/internal/schema"
	"github.com/XiaoConstantine/dspy-go/pkg/logging"

	"github.com/XiaoConstantine/dspy-go/pkg/errors"
)

type Predict struct {
	core.BaseModule
	Demos          []core.Example
	defaultOptions *core.ModuleOptions
	// Trim this prefix when restoring instructions from older ReAct programs.
	legacyInstructionPrefix string

	xmlConfig              *interceptors.XMLConfig
	xmlInterceptor         core.ModuleInterceptor
	structuredOutputConfig *interceptors.StructuredOutputConfig
	structuredCoTConfig    *interceptors.ChainOfThoughtStructuredConfig

	// adapter is the structured-output adapter chosen with WithAdapter. When it
	// is nil, the module formats and parses as it did before adapters existed.
	adapter core.Adapter
}

// Ensure Predict implements core.Module.
var _ core.Module = (*Predict)(nil)
var _ core.InterceptableModule = (*Predict)(nil)

// Ensure Predict implements demo interfaces for saving/loading.
var _ core.DemoProvider = (*Predict)(nil)
var _ core.DemoConsumer = (*Predict)(nil)

// Ensure Predict implements LMConfigProvider for saving/loading.
var _ core.LMConfigProvider = (*Predict)(nil)

// Ensure Predict saves and restores its adapter choice.
var _ core.AdapterProvider = (*Predict)(nil)
var _ core.AdapterConsumer = (*Predict)(nil)

func NewPredict(signature core.Signature) *Predict {
	baseModule := core.NewModule(signature)
	baseModule.ModuleType = "Predict"

	p := &Predict{
		BaseModule: *baseModule,
		Demos:      []core.Example{},
	}

	// Enable XML output by default for structured responses
	// Users can override with WithTextOutput() if they prefer traditional parsing
	if shouldUseXMLByDefault(signature) {
		defaultXMLConfig := interceptors.DefaultXMLConfig()
		p.WithXMLOutput(defaultXMLConfig)
	}

	return p
}

// WithName sets a semantic name for this module instance.
func (p *Predict) WithName(name string) *Predict {
	p.DisplayName = name
	return p
}

func (p *Predict) WithDefaultOptions(opts ...core.Option) *Predict {
	options := &core.ModuleOptions{}
	for _, opt := range opts {
		opt(options)
	}
	p.defaultOptions = options
	return p
}

// WithAdapter makes the module format its prompt and parse the reply with a
// structured-output adapter, such as adapters.NewXMLAdapter() or
// adapters.NewJSONAdapter(). Every call then returns all required output fields
// or a typed error from pkg/errors (ErrParseFailed, ErrTruncated, ErrRefused,
// ErrContentFiltered); a reply that cannot be parsed is never returned as an
// empty field or a raw "response" value.
//
// The adapter replaces the output mode without changing user interceptors.
// A nil adapter restores text parsing.
func (p *Predict) WithAdapter(adapter core.Adapter) *Predict {
	p.WithTextOutput()
	p.adapter = adapter
	return p
}

// GetAdapter returns the adapter chosen with WithAdapter, or nil.
func (p *Predict) GetAdapter() core.Adapter {
	return p.adapter
}

// GetAdapterInfo implements core.AdapterProvider. It returns empty strings
// when no adapter is set, so the saved program records none.
func (p *Predict) GetAdapterInfo() (string, string) {
	if p.adapter == nil {
		return "", ""
	}
	return p.adapter.Name(), p.adapter.Version()
}

// SetAdapterByName implements core.AdapterConsumer: it restores the adapter a
// saved program recorded.
func (p *Predict) SetAdapterByName(name string, _ string) error {
	adapter, err := builtinAdapter(name)
	if err != nil || adapter == nil {
		return err
	}
	p.WithAdapter(adapter)
	return nil
}

// builtinAdapter returns the built-in adapter a saved program names, or nil
// for an empty name. The version is not consulted: each has one version.
func builtinAdapter(name string) (core.Adapter, error) {
	switch strings.ToLower(strings.TrimSpace(name)) {
	case "":
		return nil, nil
	case "xml":
		return adapters.NewXMLAdapter(), nil
	case "json":
		return adapters.NewJSONAdapter(), nil
	default:
		return nil, fmt.Errorf("unknown adapter %q", name)
	}
}

// IsXMLModeEnabled returns true if XML mode is enabled for this module.
func (p *Predict) IsXMLModeEnabled() bool {
	return p.xmlConfig != nil
}

// WithXMLOutput selects XML formatting and parsing independently of user interceptors.
func (p *Predict) WithXMLOutput(config interceptors.XMLConfig) *Predict {
	p.SetXMLConfig(config)
	return p
}

// SetXMLConfig selects XML output without changing user interceptors.
func (p *Predict) SetXMLConfig(config interceptors.XMLConfig) {
	p.WithTextOutput()
	config.CustomTags = maps.Clone(config.CustomTags)
	p.xmlConfig = &config
	p.xmlInterceptor = interceptors.XMLModuleInterceptor(config)
}

// WithStructuredOutput enables native JSON structured output instead of text parsing.
// This uses the LLM's GenerateWithJSON capability to produce structured responses
// that map directly to the signature's output fields, eliminating parsing errors.
//
// Benefits:
//   - No parsing errors from malformed prefixes
//   - Strongly typed output from the LLM
//   - Works with any signature without custom prefix configuration
//   - More reliable extraction of multiple output fields
//
// Requirements:
//   - The LLM must support CapabilityJSON
//   - Falls back to text-based parsing if not supported
//
// Usage:
//
//	predict := modules.NewPredict(signature).WithStructuredOutput()
func (p *Predict) WithStructuredOutput() *Predict {
	config := interceptors.DefaultStructuredOutputConfig()
	return p.WithStructuredOutputConfig(config)
}

// WithStructuredOutputConfig enables structured output with custom configuration.
func (p *Predict) WithStructuredOutputConfig(config interceptors.StructuredOutputConfig) *Predict {
	p.WithTextOutput()
	p.structuredOutputConfig = &config
	return p
}

// WithTextOutput selects text parsing without changing user interceptors.
func (p *Predict) WithTextOutput() *Predict {
	p.xmlConfig = nil
	p.xmlInterceptor = nil
	p.structuredOutputConfig = nil
	p.structuredCoTConfig = nil
	p.adapter = nil
	return p
}

// Process runs the configured interceptors in every output mode.
func (p *Predict) Process(ctx context.Context, inputs map[string]any, opts ...core.Option) (map[string]any, error) {
	return p.ProcessWithInterceptors(ctx, inputs, nil, opts...)
}

// ProcessWithInterceptors uses the configured chain for nil and skips it for an empty slice.
func (p *Predict) ProcessWithInterceptors(ctx context.Context, inputs map[string]any, interceptors []core.ModuleInterceptor, opts ...core.Option) (map[string]any, error) {
	return p.runPrediction(ctx, inputs, p, p.processCore, interceptors, opts...)
}

// Record the outer module's result once, even if an interceptor skips generation.
// For ReAct, p identifies the trainable predictor while module supplies the
// current step's signature and demonstrations to middleware.
func (p *Predict) runPrediction(ctx context.Context, inputs map[string]any, module interface {
	core.Module
	core.DemoProvider
}, next core.ModuleHandler, chain []core.ModuleInterceptor, opts ...core.Option) (outputs map[string]any, err error) {
	if record := predtrace.Record(ctx, p, module, inputs); record != nil {
		defer func() { record(outputs, err) }()
	}
	// An optimizer trial overrides the module's defaults, but not this call's
	// options, and reaches every cache key through the call options.
	if trial := rollout.Option(ctx); trial != nil {
		opts = append([]core.Option{trial}, opts...)
	}
	if chain == nil {
		chain = p.GetInterceptors()
	}
	if len(chain) == 0 && p.xmlConfig == nil && p.structuredCoTConfig == nil {
		return next(ctx, inputs, opts...)
	}
	info := core.NewModuleInfo(module.GetDisplayName(), module.GetModuleType(), module.GetSignature()).
		WithLLM(p.LLM).
		WithDefaultOptions(p.defaultOptions).
		WithDemos(module.GetDemos())
	// Keep the output mode inside user middleware, so even an empty chain
	// parses the reply and caches distinguish formats and their settings.
	switch {
	case p.xmlConfig != nil:
		info = info.WithMetadata("xml", *p.GetXMLConfig())
		chain = append(slices.Clip(chain), p.xmlInterceptor)
	case p.structuredCoTConfig != nil:
		info = info.WithMetadata("structured_cot", *p.structuredCoTConfig)
		chain = append(slices.Clip(chain), interceptors.ChainOfThoughtStructuredInterceptor(*p.structuredCoTConfig))
	case p.structuredOutputConfig != nil:
		info = info.WithMetadata("structured_output", *p.structuredOutputConfig)
	case p.adapter != nil:
		info = info.WithMetadata("adapter", p.adapter.Name()).
			WithMetadata("adapter_version", p.adapter.Version())
	default:
		info = info.WithMetadata("output_mode", "text")
	}
	return core.ChainModuleInterceptors(chain...)(ctx, inputs, info, next, opts...)
}

func (p *Predict) callOptions(opts []core.Option) *core.ModuleOptions {
	callOptions := &core.ModuleOptions{}
	for _, opt := range opts {
		if opt != nil {
			opt(callOptions)
		}
	}
	return p.defaultOptions.MergeWith(callOptions)
}

func (p *Predict) processCore(ctx context.Context, inputs map[string]any, opts ...core.Option) (outputs map[string]any, err error) {
	options := p.callOptions(opts)
	operation := "Predict"
	if options.StreamHandler != nil && p.adapter == nil {
		operation = "PredictStream"
	}
	displayName := p.GetDisplayName()
	if displayName == p.GetModuleType() {
		displayName = operation
	}
	metadata := map[string]any{
		"module_type":   p.GetModuleType(),
		"module_config": p.GetSignature().String(),
	}
	if p.adapter != nil {
		metadata["adapter"] = p.adapter.Name()
		metadata["adapter_version"] = p.adapter.Version()
	}
	ctx, span := core.StartSpanWithContext(ctx, operation, displayName, metadata)
	defer func() {
		if err != nil {
			span.WithError(err)
		} else if !p.IsXMLModeEnabled() {
			span.WithAnnotation("outputs", outputs)
		}
		core.EndSpan(ctx)
	}()
	span.WithAnnotation("inputs", inputs)

	if err := p.ValidateInputs(inputs); err != nil {
		return nil, errors.WithFields(
			errors.Wrap(err, errors.ValidationFailed, "input validation failed"),
			errors.Fields{
				"module": "Predict",
				"inputs": inputs,
			})
	}

	llm, err := p.resolveLLM(ctx)
	if err != nil {
		return nil, err
	}

	if p.adapter != nil {
		return p.executeAdapterGeneration(ctx, llm, inputs, options, span)
	}
	sig := p.GetSignature()
	if config := p.structuredOutputConfig; config != nil && options.StreamHandler == nil && core.HasCapability(llm, core.CapabilityJSON) {
		prompt := formatPrompt(sig, p.Demos, inputs) + "\n\n" + interceptors.BuildStructuredPrompt(inputs, sig, *config)
		core.RecordLLMCall(ctx, llm)
		result, err := llm.GenerateWithJSON(ctx, prompt, options.GenerateOptions...)
		if err == nil {
			return schema.TransformJSONResult(result, sig, config.StrictSchema)
		}
		if ctx.Err() != nil {
			return nil, ctx.Err()
		}
		// A failed JSON request falls through to ordinary generation.
	}
	resp, err := p.callLLM(ctx, llm, sig, inputs, options)
	if err != nil {
		return nil, err
	}
	recordTokenUsage(ctx, resp.Usage)
	if p.IsXMLModeEnabled() && options.StreamHandler == nil {
		return map[string]any{"response": resp.Content}, nil
	}
	outputs = p.FormatOutputs(parseCompletion(stripMarkdown(resp.Content, sig), sig))
	if p.IsXMLModeEnabled() {
		// Streaming XML interceptors receive both the fields and the original reply.
		outputs["__raw_response"] = resp.Content
	}
	return outputs, nil
}

func (p *Predict) executeAdapterGeneration(ctx context.Context, llm core.LLM, inputs map[string]any, options *core.ModuleOptions, span *core.Span) (map[string]any, error) {
	res, err := p.adapter.Call(ctx, llm, p.GetSignature(), p.Demos, inputs, core.AdapterCallOptions{
		GenerateOptions: options.GenerateOptions,
		StreamHandler:   options.StreamHandler,
	})
	if err != nil {
		annotateAdapterError(span, err)
		return nil, err
	}

	recordTokenUsage(ctx, res.Usage)

	span.WithAnnotation("adapter", res.AdapterName)
	span.WithAnnotation("fallback_used", res.FallbackUsed)
	if res.SchemaEnforcement != "" {
		span.WithAnnotation("schema_enforcement", res.SchemaEnforcement)
	}
	span.WithAnnotation("cache_hit", res.CacheHit)

	return res.Outputs, nil
}

func annotateAdapterError(span *core.Span, err error) {
	if span == nil || err == nil {
		return
	}
	span.WithAnnotation("parse_error", stderrors.Is(err, errors.ErrParseFailed))
	span.WithAnnotation("truncated", stderrors.Is(err, errors.ErrTruncated))
	span.WithAnnotation("content_filtered", stderrors.Is(err, errors.ErrContentFiltered))
	span.WithAnnotation("refused", stderrors.Is(err, errors.ErrRefused))
}

func (p *Predict) resolveLLM(ctx context.Context) (core.LLM, error) {
	info := core.NewModuleInfo(p.GetDisplayName(), p.GetModuleType(), p.GetSignature()).WithLLM(p.LLM)
	llm := core.ResolveDefaultLLM(ctx, info)
	if llm == nil {
		return nil, errors.New(errors.ConfigurationError, "no LLM configured for Predict")
	}
	return llm, nil
}

// callLLM executes the appropriate LLM call based on content type.
func (p *Predict) callLLM(ctx context.Context, llm core.LLM, signature core.Signature, inputs map[string]any, finalOptions *core.ModuleOptions) (*core.LLMResponse, error) {
	logger := logging.GetLogger()
	var resp *core.LLMResponse
	var stream *core.StreamResponse
	var err error
	core.RecordLLMCall(ctx, llm)
	if core.IsMultimodalContent(signature, inputs) {
		content := core.ConvertInputsToContentBlocks(signature, inputs)
		if len(p.Demos) > 0 {
			// Keep examples textual (including media descriptions) before the query media.
			content = slices.Insert(content, 1, core.NewTextBlock(formatDemos(signature, p.Demos)))
		}
		logger.Debug(ctx, "Using multimodal content generation with %d blocks", len(content))

		if finalOptions.StreamHandler != nil {
			stream, err = llm.StreamGenerateWithContent(ctx, content, finalOptions.GenerateOptions...)
		} else {
			resp, err = llm.GenerateWithContent(ctx, content, finalOptions.GenerateOptions...)
		}
		if err != nil {
			return nil, errors.WithFields(
				errors.Wrap(err, errors.LLMGenerationFailed, "failed to generate multimodal prediction"),
				errors.Fields{
					"module":         "Predict",
					"content_blocks": len(content),
					"model":          llm.ModelID(),
				})
		}
	} else {
		prompt := formatPrompt(signature, p.Demos, inputs)
		if finalOptions.StreamHandler != nil {
			stream, err = llm.StreamGenerate(ctx, prompt, finalOptions.GenerateOptions...)
		} else {
			resp, err = llm.Generate(ctx, prompt, finalOptions.GenerateOptions...)
		}
		if err != nil {
			return nil, errors.WithFields(
				errors.Wrap(err, errors.LLMGenerationFailed, "failed to generate prediction"),
				errors.Fields{"module": "Predict", "prompt": prompt, "model": llm.ModelID()})
		}
	}
	if stream != nil {
		return collectPrediction(stream, finalOptions.StreamHandler)
	}
	logger.Debug(ctx, "LLM Completion: %v", resp.Content)
	return resp, nil
}

func recordTokenUsage(ctx context.Context, usage *core.TokenInfo) {
	if usage == nil {
		return
	}
	core.RecordTokenUsage(ctx, &core.TokenUsage{
		PromptTokens:     usage.PromptTokens,
		CompletionTokens: usage.CompletionTokens,
		TotalTokens:      usage.TotalTokens,
	})
}

// Clone gives each candidate its own demo maps. Values inside them are shared.
func (p *Predict) Clone() core.Module {
	cloned := *p
	cloned.BaseModule = *p.BaseModule.Clone().(*core.BaseModule)
	cloned.defaultOptions = p.defaultOptions.Clone()
	cloned.Demos = slices.Clone(p.Demos)
	for i, demo := range p.Demos {
		cloned.Demos[i].Inputs = maps.Clone(demo.Inputs)
		cloned.Demos[i].Outputs = maps.Clone(demo.Outputs)
	}

	if p.xmlConfig != nil {
		cloned.SetXMLConfig(*p.xmlConfig)
	}
	if p.structuredOutputConfig != nil {
		configCopy := *p.structuredOutputConfig
		cloned.structuredOutputConfig = &configCopy
	}

	return &cloned
}

// InstructionArtifacts explicitly exposes the subset of Predict state that can
// initialize an agent Harness without executing the module. Predict instances
// with runtime-only generation or interceptor behavior must be passed as tools
// or reduced to an explicit signature instead.
func (p *Predict) InstructionArtifacts() (core.Signature, []core.Example, error) {
	if p == nil {
		return core.Signature{}, nil, fmt.Errorf("Predict module is nil")
	}
	if p.defaultOptions != nil {
		return core.Signature{}, nil, fmt.Errorf("default generation options are not representable as instruction artifacts")
	}
	if p.IsXMLModeEnabled() || p.structuredOutputConfig != nil || p.structuredCoTConfig != nil || len(p.GetInterceptors()) > 0 {
		return core.Signature{}, nil, fmt.Errorf("output/interceptor behavior is not representable as instruction artifacts")
	}
	return p.GetSignature(), p.GetDemos(), nil
}

func (p *Predict) GetDemos() []core.Example {
	return p.Demos
}

// GetXMLConfig returns a snapshot. Apply changes with SetXMLConfig.
func (p *Predict) GetXMLConfig() *interceptors.XMLConfig {
	if p.xmlConfig == nil {
		return nil
	}
	config := *p.xmlConfig
	config.CustomTags = maps.Clone(config.CustomTags)
	return &config
}

func collectPrediction(stream *core.StreamResponse, handler core.StreamHandler) (*core.LLMResponse, error) {
	if stream.Cancel != nil {
		defer stream.Cancel()
	}
	var fullContent strings.Builder
	var tokenUsage core.TokenInfo
	done := false
	for chunk := range stream.ChunkChannel {
		if chunk.Error != nil {
			return nil, chunk.Error
		}
		if chunk.Usage != nil {
			tokenUsage.PromptTokens = chunk.Usage.PromptTokens
			tokenUsage.CompletionTokens += chunk.Usage.CompletionTokens
			tokenUsage.TotalTokens = tokenUsage.PromptTokens + tokenUsage.CompletionTokens
		}

		fullContent.WriteString(chunk.Content)
		if err := handler(chunk); err != nil {
			return nil, err
		}
		if chunk.Done {
			done = true
			break
		}
	}
	if !done {
		if err := handler(core.StreamChunk{Done: true}); err != nil {
			return nil, err
		}
	}
	return &core.LLMResponse{Content: fullContent.String(), Usage: &tokenUsage}, nil
}

func formatPrompt(signature core.Signature, demos []core.Example, inputs map[string]any) string {
	var sb strings.Builder

	// Write the instruction
	sb.WriteString(fmt.Sprintf("Given the fields '%s', produce the fields '%s'.\n\n",
		core.JoinFieldNames(core.InputFieldsToFields(signature.Inputs)),
		core.JoinFieldNames(core.OutputFieldsToFields(signature.Outputs)),
	))

	for _, field := range signature.Outputs {
		if field.Prefix != "" {
			sb.WriteString(fmt.Sprintf("The %s field should start with '%s' followed by the content on new lines.\n",
				field.Name, field.Prefix))
		}
		if field.Description != "" {
			sb.WriteString(fmt.Sprintf(" %s", field.Description))
			sb.WriteString("\n")
		}
	}
	sb.WriteString("\n")

	// Add the instruction if present
	if signature.Instruction != "" {
		sb.WriteString(signature.Instruction + "\n\n")
	}
	if context, ok := inputs["conversation_context"].(string); ok && context != "" {
		sb.WriteString("===== CONVERSATION HISTORY =====\n")
		sb.WriteString(context)
		sb.WriteString("\n===== END HISTORY =====\n\n")
	}

	sb.WriteString(formatDemos(signature, demos))

	// Write the current input
	sb.WriteString("---\n\n")
	for _, field := range signature.Inputs {
		value := inputs[field.Name]

		valueStr := fmt.Sprintf("%v", value)
		// If the value is a ContentBlock of the correct type, use its custom string representation.
		if block, ok := value.(core.ContentBlock); ok && block.Type == field.Type {
			valueStr = block.String()
		}

		sb.WriteString(fmt.Sprintf("%s: %s\n", field.Name, valueStr))
	}

	return sb.String()
}

func formatDemos(signature core.Signature, demos []core.Example) string {
	var sb strings.Builder
	for _, demo := range demos {
		sb.WriteString("---\n\n")
		for _, field := range signature.Inputs {
			if value, ok := demo.Inputs[field.Name]; ok && value != nil {
				fmt.Fprintf(&sb, "%s: %v\n", field.Name, value)
			}
		}
		for _, field := range signature.Outputs {
			if value, ok := demo.Outputs[field.Name]; ok && value != nil {
				fmt.Fprintf(&sb, "%s: %v\n", field.Name, value)
			}
		}
		sb.WriteString("\n")
	}
	return sb.String()
}

func stripMarkdown(content string, signature core.Signature) string {
	// First, try to parse as JSON if it looks like JSON
	if strings.Contains(content, "```json") && strings.Contains(content, "```") {
		return parseJSONResponse(content, signature)
	}

	// Fall back to original prefix-based parsing
	// Define a map to track each field's content
	fieldContents := make(map[string][]string)

	// Helper to find which field a prefix belongs to
	findField := func(line string) (string, string) {
		for _, field := range signature.Outputs {
			prefix := strings.TrimSpace(field.Prefix)
			if prefix != "" && strings.HasPrefix(strings.ToLower(line), strings.ToLower(prefix)) {
				// Return the field name and the content after the prefix
				content := strings.TrimPrefix(strings.TrimSpace(line), prefix)
				return field.Name, content
			}
		}
		return "", ""
	}

	// Process the content line by line
	var currentField string
	lines := strings.Split(content, "\n")

	for _, line := range lines {
		// First, clean basic markdown formatting
		cleaned := cleanBasicMarkdown(line)

		// Check if this line starts a new field
		if fieldName, remainingContent := findField(cleaned); fieldName != "" {
			currentField = fieldName
			// If there's content after the prefix, add it
			if remainingContent != "" {
				fieldContents[currentField] = append(fieldContents[currentField], remainingContent)
			}
			continue
		}

		// If we're in a field, add the content
		if currentField != "" {
			// Skip empty lines at the start of a section
			if len(fieldContents[currentField]) == 0 && strings.TrimSpace(cleaned) == "" {
				continue
			}
			fieldContents[currentField] = append(fieldContents[currentField], cleaned)
		}
	}

	// Rebuild the content with clean formatting
	var result strings.Builder
	for _, field := range signature.Outputs {
		content := fieldContents[field.Name]
		if len(content) > 0 {
			// Add the field prefix
			result.WriteString(field.Prefix)
			result.WriteString("\n")

			// Process the content based on its structure
			if isStructuredContent(content[0]) {
				// Preserve structure (like XML or JSON)
				result.WriteString(preserveStructure(content))
			} else {
				// Clean unstructured content
				result.WriteString(cleanUnstructuredLines(content))
			}
			result.WriteString("\n\n")
		}
	}

	return strings.TrimSpace(result.String())
}

func cleanBasicMarkdown(line string) string {
	// Remove bold markers
	line = strings.ReplaceAll(line, "**", "")

	// Remove code block markers
	line = strings.ReplaceAll(line, "```xml", "")
	line = strings.ReplaceAll(line, "```markdown", "")
	line = strings.ReplaceAll(line, "```", "")

	// Remove bullet points
	line = strings.TrimPrefix(strings.TrimSpace(line), "-")
	line = strings.TrimPrefix(strings.TrimSpace(line), "*")

	return strings.TrimSpace(line)
}

func isStructuredContent(line string) bool {
	trimmed := strings.TrimSpace(line)
	return strings.HasPrefix(trimmed, "<") ||
		strings.HasPrefix(trimmed, "{") ||
		strings.HasPrefix(trimmed, "[")
}

func preserveStructure(content []string) string {
	// Join with newlines to maintain structure
	return strings.Join(content, "\n")
}

func parseCompletion(completion string, signature core.Signature) map[string]any {
	outputs := make(map[string]any)

	// We'll track sections and their content
	type section struct {
		name       string   // The field name
		startLine  int      // Where the section content begins
		content    []string // The accumulated content lines
		inProgress bool     // Whether we're currently collecting this section
	}

	// Initialize our sections based on signature
	sections := make(map[string]*section)
	for _, field := range signature.Outputs {
		sections[field.Name] = &section{
			name:       field.Name,
			content:    make([]string, 0),
			inProgress: false,
		}
	}

	// Process the content line by line, keeping track of section boundaries
	lines := strings.Split(completion, "\n")
	var currentSection *section

	for i := 0; i < len(lines); i++ {
		line := strings.TrimSpace(lines[i])
		if line == "" {
			continue
		}

		// Check if this line starts a new section
		foundNewSection := false
		for _, field := range signature.Outputs {
			prefix := strings.TrimSpace(field.Prefix)
			if prefix != "" && strings.HasPrefix(strings.ToLower(line), strings.ToLower(prefix)) {
				// If we were collecting another section, finalize it
				if currentSection != nil {
					currentSection.inProgress = false
				}

				// Start the new section
				section := sections[field.Name]
				section.startLine = i + 1 // Content starts on next line
				section.inProgress = true
				currentSection = section
				foundNewSection = true
				break
			}
		}

		// If this isn't a section marker and we have a current section, add the content
		if !foundNewSection && currentSection != nil && currentSection.inProgress {
			currentSection.content = append(currentSection.content, line)
		}
	}

	// Process each section's content
	for name, section := range sections {
		if len(section.content) > 0 {
			// Join the content lines while preserving structure
			content := strings.Join(section.content, "\n")

			// Clean up any remaining markdown artifacts
			content = strings.TrimSpace(content)

			// Handle common content patterns (XML, JSON, etc.)
			content = preserveStructuredContent(content)

			outputs[name] = content
		}
	}

	return outputs
}

// preserveStructuredContent handles various types of structured content.
func preserveStructuredContent(content string) string {
	// First, detect if this is structured content by checking common patterns
	trimmed := strings.TrimSpace(content)

	// Handle XML-like content
	if strings.HasPrefix(trimmed, "<") && strings.HasSuffix(trimmed, ">") {
		// Preserve XML indentation and structure
		return preserveXMLStructure(content)
	}

	return cleanUnstructuredContent(content)
}

func preserveXMLStructure(content string) string {
	// Preserve XML formatting while cleaning any artifacts
	lines := strings.Split(content, "\n")
	var cleaned []string

	for _, line := range lines {
		// Preserve indentation
		indent := countLeadingSpaces(line)
		trimmed := strings.TrimSpace(line)

		// Skip empty lines
		if trimmed == "" {
			continue
		}

		// Rebuild the line with proper indentation
		cleaned = append(cleaned, strings.Repeat(" ", indent)+trimmed)
	}

	return strings.Join(cleaned, "\n")
}

func countLeadingSpaces(s string) int {
	return len(s) - len(strings.TrimLeft(s, " \t"))
}

// cleanUnstructuredContent handles unstructured content by removing empty lines.
// It takes a string, splits it by newlines, and removes blank lines.
func cleanUnstructuredContent(content string) string {
	return cleanUnstructuredLines(strings.Split(content, "\n"))
}

// cleanUnstructuredLines handles unstructured content by removing empty lines from a slice.
// This is the core implementation used by cleanUnstructuredContent.
func cleanUnstructuredLines(lines []string) string {
	var cleaned []string
	for _, line := range lines {
		if strings.TrimSpace(line) != "" {
			cleaned = append(cleaned, line)
		}
	}
	return strings.Join(cleaned, "\n")
}

// Note: ValidateInputs and FormatOutputs are inherited from BaseModule.
// Predict relies on the embedded BaseModule implementation.

// SetSignature keeps wrapper formatting out of the trainable instruction.
func (p *Predict) SetSignature(signature core.Signature) {
	signature.Instruction = strings.TrimPrefix(signature.Instruction, p.legacyInstructionPrefix)
	p.BaseModule.SetSignature(signature)
}

// SetDemos replaces the predictor's demonstrations. For ReAct text steps,
// include thought and action in each example's outputs alongside the task result.
func (p *Predict) SetDemos(demos []core.Example) {
	p.Demos = demos
}

func (p *Predict) SetLLM(llm core.LLM) {
	p.BaseModule.SetLLM(llm)
}

// GetLLMIdentifier implements the LMConfigProvider interface.
func (p *Predict) GetLLMIdentifier() map[string]string {
	llm := p.LLM
	if llm == nil {
		llm = core.GetDefaultLLM()
	}
	if llm == nil {
		return nil
	}
	return map[string]string{
		"provider": llm.ProviderName(),
		"model":    llm.ModelID(),
	}
}

// parseJSONResponse extracts JSON content from markdown code blocks and formats it for field parsing.
func parseJSONResponse(content string, signature core.Signature) string {
	// Extract JSON from markdown code blocks
	jsonStart := strings.Index(content, "```json")
	if jsonStart == -1 {
		return content // Fall back to original content if no JSON block found
	}

	jsonStart += len("```json")
	jsonEnd := strings.Index(content[jsonStart:], "```")
	if jsonEnd == -1 {
		return content // Fall back if no closing ```
	}

	jsonContent := strings.TrimSpace(content[jsonStart : jsonStart+jsonEnd])

	// Parse the JSON
	var jsonData map[string]any
	if err := json.Unmarshal([]byte(jsonContent), &jsonData); err != nil {
		return content // Fall back if JSON parsing fails
	}

	// Convert JSON to field prefix format expected by parseCompletion
	var result strings.Builder
	for _, field := range signature.Outputs {
		if value, ok := jsonData[field.Name]; ok {
			// Add the field with its prefix
			result.WriteString(field.Prefix)
			result.WriteString("\n")

			// Add the value, handling both string and other types
			switch v := value.(type) {
			case string:
				result.WriteString(v)
			default:
				result.WriteString(fmt.Sprintf("%v", v))
			}
			result.WriteString("\n\n")
		}
	}

	return strings.TrimSpace(result.String())
}

// ProcessTyped converts typed inputs and outputs around the legacy map-based
// module API. Type parameters constrain call-site types; conversion errors are
// reported at runtime.
func (p *Predict) ProcessTyped[TInput, TOutput any](ctx context.Context, inputs TInput, opts ...core.Option) (TOutput, error) {
	return core.ProcessTyped[TInput, TOutput](ctx, p, inputs, opts...)
}

// ProcessTyped converts typed inputs and outputs around the legacy map-based
// module API. Type parameters constrain call-site types; conversion errors are
// reported at runtime.
// It is retained for compatibility; new code may use predict.ProcessTyped.
func ProcessTyped[TInput, TOutput any](ctx context.Context, predict *Predict, inputs TInput, opts ...core.Option) (TOutput, error) {
	return predict.ProcessTyped[TInput, TOutput](ctx, inputs, opts...)
}

// ProcessTypedWithValidation provides type-safe processing with input and output validation.
func (p *Predict) ProcessTypedWithValidation[TInput, TOutput any](ctx context.Context, inputs TInput, opts ...core.Option) (TOutput, error) {
	return core.ProcessTypedWithValidation[TInput, TOutput](ctx, p, inputs, opts...)
}

// ProcessTypedWithValidation provides type-safe processing with input and output validation.
// It is retained for compatibility; new code may use predict.ProcessTypedWithValidation.
func ProcessTypedWithValidation[TInput, TOutput any](ctx context.Context, predict *Predict, inputs TInput, opts ...core.Option) (TOutput, error) {
	return predict.ProcessTypedWithValidation[TInput, TOutput](ctx, inputs, opts...)
}

// NewTypedPredict creates a new type-safe Predict module from a typed signature.
// Typed modules use text-based parsing by default since they typically rely on prefixes.
func NewTypedPredict[TInput, TOutput any]() *Predict {
	predict := NewPredict(core.SignatureOf[TInput, TOutput]()).WithTextOutput()
	// Use clearer variable names for type display
	var i TInput
	var o TOutput
	predict.DisplayName = fmt.Sprintf("TypedPredict[%T,%T]", i, o)

	return predict
}

// shouldUseXMLByDefault determines if XML output should be enabled by default
// based on the signature characteristics.
//
// The heuristic uses structural properties of the signature rather than fragile
// string matching against field names:
//   - Multiple output fields benefit from structured XML parsing
//   - Single fields with descriptions suggest complex content needing structure
func shouldUseXMLByDefault(signature core.Signature) bool {
	// Enable XML by default for signatures with multiple output fields
	// as they benefit most from structured output
	if len(signature.Outputs) > 1 {
		return true
	}

	// For single output fields, use XML if the field has a non-trivial description
	// This indicates the author expects structured/complex content
	if len(signature.Outputs) == 1 {
		output := signature.Outputs[0]
		// A description longer than a short phrase suggests complex output
		const minDescriptionLength = 20
		if len(output.Description) >= minDescriptionLength {
			return true
		}
	}

	// Default to text mode for backward compatibility with simple fields
	// Users can opt in with WithXMLOutput() if they want structured output
	return false
}
