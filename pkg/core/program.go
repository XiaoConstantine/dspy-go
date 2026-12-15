package core

import (
	"context"
	"maps"
	"reflect"
	"slices"

	"github.com/XiaoConstantine/dspy-go/pkg/errors"
)

// ForwardFactory rebuilds a program forward function against a specific module map.
// Programs created with a factory can safely rebind their forward logic during Clone().
type ForwardFactory func(modules map[string]Module) func(context.Context, map[string]any) (map[string]any, error)

// Program represents a complete DSPy pipeline or workflow.
type Program struct {
	Modules map[string]Module
	Forward func(ctx context.Context, inputs map[string]any) (map[string]any, error)

	forwardFactory ForwardFactory
}

// NewProgram creates a program with a fixed forward function. For optimization,
// use NewProgramFromModule or NewProgramWithForwardFactory so clones run their own modules.
func NewProgram(modules map[string]Module, forward func(context.Context, map[string]any) (map[string]any, error)) Program {
	return Program{
		Modules: modules,
		Forward: forward,
	}
}

// NewProgramFromModule runs one named module. Clones and optimizer candidates
// run their own copy of the module. The name is also its key in saved programs.
// To optimize nested predictors, implement [SubModuleProvider] on each
// composite and clone its children independently.
func NewProgramFromModule(name string, module Module) Program {
	return NewProgramWithForwardFactory(map[string]Module{name: module}, func(bound map[string]Module) func(context.Context, map[string]any) (map[string]any, error) {
		return func(ctx context.Context, inputs map[string]any) (map[string]any, error) {
			m := bound[name]
			if m == nil {
				return nil, errors.New(errors.InvalidWorkflowState, "missing program module: "+name)
			}
			return m.Process(ctx, inputs)
		}
	})
}

// NewProgramWithForwardFactory creates a program whose forward function can be
// safely rebound against cloned or replaced modules.
func NewProgramWithForwardFactory(modules map[string]Module, factory ForwardFactory) Program {
	program := Program{Modules: modules}
	program.SetForwardFactory(factory)
	return program
}

// Execute runs the program with the given inputs.
func (p Program) Execute(ctx context.Context, inputs map[string]any) (map[string]any, error) {
	if p.Forward == nil {
		return nil, errors.New(errors.InvalidWorkflowState, "forward function is not defined")
	}
	// Ensure we have execution state
	if GetExecutionState(ctx) == nil {
		ctx = WithExecutionState(ctx)
	}

	ctx, span := StartSpan(ctx, "Program")
	defer EndSpan(ctx)

	span.WithAnnotation("inputs", inputs)
	outputs, err := p.Forward(ctx, inputs)
	if err != nil {
		span.WithError(err)
		return nil, err
	}

	span.WithAnnotation("outputs", outputs)
	return outputs, nil
}

// GetSignature returns the signature of the first module by name.
func (p Program) GetSignature() Signature {
	if len(p.Modules) == 0 {
		return Signature{}
	}
	return p.GetModules()[0].GetSignature()
}

// Clone copies the modules. Only a forward factory can rebind the forward
// function to the copies; an ordinary closure retains its captured modules.
func (p Program) Clone() Program {
	modulesCopy := make(map[string]Module, len(p.Modules))
	for name, module := range p.Modules {
		modulesCopy[name] = module.Clone()
	}

	return p.RebindModules(modulesCopy)
}

// RebindModules returns a new program with the provided module map.
// When a forward factory is available, the returned program rebuilds its forward
// function against the supplied modules; otherwise it preserves the original
// forward function pointer.
func (p Program) RebindModules(modules map[string]Module) Program {
	if p.forwardFactory != nil {
		return NewProgramWithForwardFactory(modules, p.forwardFactory)
	}
	return NewProgram(modules, p.Forward)
}

// HasForwardFactory reports whether clones of the program run their own
// modules. A program built with NewProgram keeps calling the modules its
// forward function captured, so changes to a clone's modules have no effect.
func (p Program) HasForwardFactory() bool {
	return p.forwardFactory != nil
}

// Equal checks if two Programs are equivalent.
func (p Program) Equal(other Program) bool {
	if p.Forward == nil && other.Forward != nil || p.Forward != nil && other.Forward == nil {
		return false
	}
	if len(p.Modules) != len(other.Modules) {
		return false
	}
	for name, module := range p.Modules {
		otherModule, exists := other.Modules[name]
		if !exists {
			return false
		}
		if !reflect.DeepEqual(module.GetSignature(), otherModule.GetSignature()) {
			return false
		}
	}
	return true
}

// AddModule adds or replaces a module and rebuilds factory-bound forwards.
func (p *Program) AddModule(name string, module Module) {
	if p.Modules == nil {
		p.Modules = make(map[string]Module)
	}
	p.Modules[name] = module
	if p.forwardFactory != nil {
		p.Forward = p.forwardFactory(p.Modules)
	}
}

// SetForward sets the forward function for the Program.
func (p *Program) SetForward(forward func(context.Context, map[string]any) (map[string]any, error)) {
	p.Forward = forward
	p.forwardFactory = nil
}

// SetForwardFactory sets a clone-safe forward factory for the Program.
func (p *Program) SetForwardFactory(factory ForwardFactory) {
	p.forwardFactory = factory
	if factory != nil {
		p.Forward = factory(p.Modules)
	} else {
		p.Forward = nil
	}
}

// GetModules returns all modules in deterministic alphabetical order by name.
// This ensures consistent behavior across operations that iterate over modules.
func (p *Program) GetModules() []Module {
	modules := make([]Module, len(p.Modules))
	for i, name := range slices.Sorted(maps.Keys(p.Modules)) {
		modules[i] = p.Modules[name]
	}
	return modules
}
