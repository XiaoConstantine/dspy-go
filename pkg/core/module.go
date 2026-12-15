package core

import (
	"context"
	"fmt"
	"maps"
	"reflect"
	"slices"
	"strings"

	"github.com/XiaoConstantine/dspy-go/pkg/errors"
	"github.com/XiaoConstantine/dspy-go/pkg/internal/structtag"
	"github.com/XiaoConstantine/dspy-go/pkg/utils"
)

// Module represents a basic unit of computation in DSPy.
type Module interface {
	// Process executes the module's logic
	Process(ctx context.Context, inputs map[string]any, opts ...Option) (map[string]any, error)

	// GetSignature returns the module's input and output signature
	GetSignature() Signature

	SetSignature(signature Signature)

	// SetLLM sets the language model for the module
	SetLLM(llm LLM)

	// Clone returns a module with independent optimizable state. Changing
	// its signature, demonstrations, interceptors or model selection must
	// not affect the original. Clones may share read-only data (including
	// values inside examples) and concurrency-safe dependencies such as LLMs.
	Clone() Module

	// GetDisplayName returns a human-readable name for this module instance
	GetDisplayName() string

	// GetModuleType returns the category/type of this module
	GetModuleType() string
}

// InterceptableModule extends Module with interceptor support.
// This interface provides backward-compatible enhancement for modules that support interceptors.
type InterceptableModule interface {
	Module

	// ProcessWithInterceptors executes the module's logic with interceptor support
	ProcessWithInterceptors(ctx context.Context, inputs map[string]any, interceptors []ModuleInterceptor, opts ...Option) (map[string]any, error)

	// SetInterceptors sets the default interceptors for this module instance
	SetInterceptors(interceptors []ModuleInterceptor)

	// GetInterceptors returns the current interceptors for this module
	GetInterceptors() []ModuleInterceptor

	// ClearInterceptors removes all interceptors from this module
	ClearInterceptors()
}

type Option func(*ModuleOptions)

type StreamHandler func(chunk StreamChunk) error

// WithStreamHandler returns an option to enable streaming.
func WithStreamHandler(handler StreamHandler) Option {
	return func(o *ModuleOptions) {
		o.StreamHandler = handler
	}
}

// ModuleOptions holds configuration that can be passed to modules.
type ModuleOptions struct {
	// LLM generation options
	GenerateOptions []GenerateOption

	StreamHandler StreamHandler
}

// WithGenerateOptions adds LLM generation options.
func WithGenerateOptions(opts ...GenerateOption) Option {
	return func(o *ModuleOptions) {
		o.GenerateOptions = append(o.GenerateOptions, opts...)
	}
}

// Clone creates a copy of ModuleOptions.
func (o *ModuleOptions) Clone() *ModuleOptions {
	if o == nil {
		return nil
	}
	return &ModuleOptions{
		GenerateOptions: append([]GenerateOption{}, o.GenerateOptions...),
		StreamHandler:   o.StreamHandler, // Copy the StreamHandler reference
	}
}

// MergeWith merges this options with other options, with other taking precedence.
func (o *ModuleOptions) MergeWith(other *ModuleOptions) *ModuleOptions {
	if other == nil {
		return o.Clone()
	}
	merged := o.Clone()
	if merged == nil {
		merged = &ModuleOptions{}
	}
	merged.GenerateOptions = append(merged.GenerateOptions, other.GenerateOptions...)
	// If other has a StreamHandler, it takes precedence
	if other.StreamHandler != nil {
		merged.StreamHandler = other.StreamHandler
	}
	return merged
}

func WithOptions(opts ...Option) Option {
	return func(o *ModuleOptions) {
		for _, opt := range opts {
			opt(o)
		}
	}
}

// BaseModule provides a basic implementation of the Module interface.
type BaseModule struct {
	Signature    Signature
	LLM          LLM
	DisplayName  string
	ModuleType   string
	interceptors []ModuleInterceptor // Default interceptors for this module instance
}

// GetSignature returns the module's signature.
func (bm *BaseModule) GetSignature() Signature {
	return bm.Signature
}

// SetLLM sets the language model for the module.
func (bm *BaseModule) SetLLM(llm LLM) {
	bm.LLM = llm
}

func (bm *BaseModule) SetSignature(signature Signature) {
	bm.Signature = signature
}

// GetDisplayName returns the human-readable name for this module instance.
func (bm *BaseModule) GetDisplayName() string {
	if bm.DisplayName != "" {
		return bm.DisplayName
	}
	return bm.GetModuleType()
}

// GetModuleType returns the category/type of this module.
func (bm *BaseModule) GetModuleType() string {
	if bm.ModuleType != "" {
		return bm.ModuleType
	}
	return "BaseModule"
}

// Process is a placeholder implementation and should be overridden by specific modules.
func (bm *BaseModule) Process(ctx context.Context, inputs map[string]any, opts ...Option) (map[string]any, error) {
	return nil, errors.New(errors.UnsupportedOperation, "Process method not implemented")
}

// Clone copies the editable fields and interceptor list, sharing the LLM.
func (bm *BaseModule) Clone() Module {
	clone := *bm
	clone.Signature.Inputs = slices.Clone(bm.Signature.Inputs)
	clone.Signature.Outputs = slices.Clone(bm.Signature.Outputs)
	clone.interceptors = slices.Clone(bm.interceptors)
	return &clone
}

// ProcessWithInterceptors executes the module's logic with interceptor support.
// If no interceptors are provided, it falls back to using the module's default interceptors.
// Note: This method should be called on the concrete module type, not BaseModule directly.
func (bm *BaseModule) ProcessWithInterceptors(ctx context.Context, inputs map[string]any, interceptors []ModuleInterceptor, opts ...Option) (map[string]any, error) {
	// This is a fallback implementation that uses the BaseModule's Process method.
	// Concrete types should override this method to call their own Process implementation.
	return bm.ProcessWithInterceptorsImpl(ctx, inputs, interceptors, bm.Process, opts...)
}

// ProcessWithInterceptorsImpl is a helper method that implements the interceptor logic.
// It accepts a process function as a parameter to allow concrete types to pass their own Process method.
func (bm *BaseModule) ProcessWithInterceptorsImpl(ctx context.Context, inputs map[string]any, interceptors []ModuleInterceptor, processFunc func(context.Context, map[string]any, ...Option) (map[string]any, error), opts ...Option) (map[string]any, error) {
	// Use provided interceptors, or fall back to module's default interceptors
	if interceptors == nil {
		interceptors = bm.interceptors
	}

	// Create module info for interceptors
	info := NewModuleInfo(bm.GetDisplayName(), bm.GetModuleType(), bm.GetSignature()).WithLLM(bm.LLM)

	// Chain the interceptors
	chainedInterceptor := ChainModuleInterceptors(interceptors...)

	// Execute with interceptors
	result, err := chainedInterceptor(ctx, inputs, info, processFunc, opts...)
	return result, err
}

// SetInterceptors sets the default interceptors for this module instance.
func (bm *BaseModule) SetInterceptors(interceptors []ModuleInterceptor) {
	bm.interceptors = make([]ModuleInterceptor, len(interceptors))
	copy(bm.interceptors, interceptors)
}

// GetInterceptors returns the current interceptors for this module.
func (bm *BaseModule) GetInterceptors() []ModuleInterceptor {
	result := make([]ModuleInterceptor, len(bm.interceptors))
	copy(result, bm.interceptors)
	return result
}

// ClearInterceptors removes all interceptors from this module.
func (bm *BaseModule) ClearInterceptors() {
	bm.interceptors = nil
}

// NewModule creates a new base module with the given signature.
func NewModule(signature Signature) *BaseModule {
	return &BaseModule{
		Signature:    signature,
		interceptors: make([]ModuleInterceptor, 0),
	}
}

// ValidateInputs checks if the provided inputs match the module's input signature.
func (bm *BaseModule) ValidateInputs(inputs map[string]any) error {
	for _, field := range bm.Signature.Inputs {
		if _, ok := inputs[field.Name]; !ok {
			return errors.New(errors.ValidationFailed, "missing required input: "+field.Name)
		}
	}
	return nil
}

// FormatOutputs ensures that the output map contains all fields specified in the output signature.
func (bm *BaseModule) FormatOutputs(outputs map[string]any) map[string]any {
	formattedOutputs := make(map[string]any)
	for _, field := range bm.Signature.Outputs {
		if value, ok := outputs[field.Name]; ok {
			formattedOutputs[field.Name] = value
		} else {
			formattedOutputs[field.Name] = nil
		}
	}
	return formattedOutputs
}

// SubModuleProvider exposes a composite's children to optimizers and SaveProgram.
// GetSubModules must return the live children used by Process in stable order.
// Clone must copy those children independently, preserving that order.
// Program optimizers tune only Predict instances reachable through this tree.
// A signature alone does not make a custom module trainable.
type SubModuleProvider interface {
	GetSubModules() []Module
}

// Composable is an interface for modules that can be composed with other modules.
type Composable interface {
	Module
	Compose(next Module) Module
	GetSubModules() []Module
	SetSubModules([]Module)
}

// ModuleChain represents a chain of modules.
type ModuleChain struct {
	BaseModule
	Modules []Module
}

// NewModuleChain creates a new module chain.
func NewModuleChain(modules ...Module) *ModuleChain {
	// Compute the combined signature
	var inputs []InputField
	var outputs []OutputField
	for i, m := range modules {
		sig := m.GetSignature()
		if i == 0 {
			inputs = sig.Inputs
		}
		if i == len(modules)-1 {
			outputs = sig.Outputs
		}
	}

	return &ModuleChain{
		Signature:  Signature{Inputs: inputs, Outputs: outputs},
		ModuleType: "ModuleChain",
		Modules:    modules,
	}
}

// Process executes each module in sequence, merging prior outputs into the
// next module's inputs while returning the last module's outputs.
func (mc *ModuleChain) Process(ctx context.Context, inputs map[string]any, opts ...Option) (map[string]any, error) {
	if len(mc.Modules) == 0 {
		return maps.Clone(inputs), nil
	}

	currentInputs := maps.Clone(inputs)
	if currentInputs == nil {
		currentInputs = make(map[string]any)
	}

	var lastOutputs map[string]any
	for i, module := range mc.Modules {
		if module == nil {
			return nil, errors.New(errors.InvalidWorkflowState, "module chain contains nil module")
		}

		outputs, err := module.Process(ctx, currentInputs, opts...)
		if err != nil {
			return nil, err
		}
		lastOutputs = outputs

		if i == len(mc.Modules)-1 {
			break
		}

		nextInputs := maps.Clone(currentInputs)
		if nextInputs == nil {
			nextInputs = make(map[string]any)
		}
		for key, value := range outputs {
			nextInputs[key] = value
		}
		currentInputs = nextInputs
	}

	return lastOutputs, nil
}

// SetLLM sets the LLM on the chain and propagates it to child modules.
func (mc *ModuleChain) SetLLM(llm LLM) {
	mc.BaseModule.SetLLM(llm)
	for _, module := range mc.Modules {
		if module != nil {
			module.SetLLM(llm)
		}
	}
}

// GetSubModules returns the chained modules in execution order.
func (mc *ModuleChain) GetSubModules() []Module {
	return mc.Modules
}

// Clone clones each position independently, even when two positions use
// the same module, so optimizers can tune them separately.
func (mc *ModuleChain) Clone() Module {
	modules := make([]Module, len(mc.Modules))
	for i, module := range mc.Modules {
		if module != nil {
			modules[i] = module.Clone()
		}
	}

	baseClone := mc.BaseModule.Clone().(*BaseModule)
	return &ModuleChain{
		BaseModule: *baseClone,
		Modules:    modules,
	}
}

// ProcessTyped converts between Go values and a module's input and output maps.
func ProcessTyped[TInput, TOutput any](ctx context.Context, module Module, inputs TInput, opts ...Option) (TOutput, error) {
	return processTyped[TOutput](ctx, module, inputs, false, opts...)
}

// ProcessTypedWithValidation requires non-optional outputs under their signature
// names, even when map conversion alone would accept the Go field name. Fields
// tagged required also reject empty strings and nil values, but allow false and 0.
func ProcessTypedWithValidation[TInput, TOutput any](ctx context.Context, module Module, inputs TInput, opts ...Option) (TOutput, error) {
	return processTyped[TOutput](ctx, module, inputs, true, opts...)
}

func processTyped[O any](ctx context.Context, module Module, inputs any, validate bool, opts ...Option) (O, error) {
	var zero O
	if validate {
		if err := validateRequiredFields(inputs, "input"); err != nil {
			return zero, errors.WithFields(errors.Wrap(err, errors.ValidationFailed, "typed input validation failed"),
				errors.Fields{"module": module.GetModuleType(), "type": fmt.Sprintf("%T", inputs)})
		}
	}
	in, err := utils.ConvertTypedInputsToLegacy(inputs)
	if err != nil {
		return zero, errors.WithFields(errors.Wrap(err, errors.InvalidInput, "failed to convert typed inputs"),
			errors.Fields{"module": module.GetModuleType(), "type": fmt.Sprintf("%T", inputs)})
	}
	out, err := module.Process(ctx, in, opts...)
	if err != nil {
		return zero, err
	}
	if validate {
		if missing := SignatureOf[struct{}, O]().MissingOutputs(out); len(missing) != 0 {
			return zero, errors.WithFields(errors.New(errors.ValidationFailed, "typed output validation failed: missing required fields: "+strings.Join(missing, ", ")),
				errors.Fields{"module": module.GetModuleType(), "type": fmt.Sprintf("%T", zero)})
		}
	}
	result, err := utils.ConvertLegacyOutputsToTyped[O](out)
	if err != nil {
		return zero, errors.WithFields(errors.Wrap(err, errors.InvalidResponse, "failed to convert legacy outputs"),
			errors.Fields{"module": module.GetModuleType(), "type": fmt.Sprintf("%T", zero), "outputs": out})
	}
	if validate {
		if err := validateRequiredFields(result, "output"); err != nil {
			return zero, errors.WithFields(errors.Wrap(err, errors.ValidationFailed, "typed output validation failed"),
				errors.Fields{"module": module.GetModuleType(), "type": fmt.Sprintf("%T", zero)})
		}
	}
	return result, nil
}

func validateRequiredFields(value any, direction string) error {
	v := reflect.Indirect(reflect.ValueOf(value))
	if !v.IsValid() {
		return fmt.Errorf("%s cannot be nil", direction)
	}
	if v.Kind() != reflect.Struct {
		return nil
	}
	for sf := range v.Type().Fields() {
		if !sf.IsExported() {
			continue
		}
		name, presence := structtag.Parse(sf)
		if presence != "required" {
			continue
		}
		field := v.FieldByIndex(sf.Index)
		switch field.Kind() {
		case reflect.String, reflect.Pointer, reflect.Map, reflect.Slice, reflect.Interface:
			if field.IsZero() {
				return fmt.Errorf("required %s field '%s' cannot be empty", direction, name)
			}
		}
	}
	return nil
}

// ShallowCopyMap returns a shallow copy of the provided map.
//
// Deprecated: use maps.Clone.
func ShallowCopyMap[V any](input map[string]V) map[string]V {
	return maps.Clone(input)
}
