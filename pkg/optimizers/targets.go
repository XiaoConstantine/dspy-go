package optimizers

import (
	"fmt"
	"maps"
	"reflect"
	"slices"

	"github.com/XiaoConstantine/dspy-go/pkg/core"
	"github.com/XiaoConstantine/dspy-go/pkg/internal/predtrace"
	"github.com/XiaoConstantine/dspy-go/pkg/modules"
)

type instructionTarget struct {
	name string
	*modules.Predict
}

// Number only predictors, in root-name order then child order. Preprocessing
// steps must not shift the names used to pair teacher and student demos.
func instructionTargets(program core.Program) []instructionTarget {
	var targets []instructionTarget
	// A shared predictor has one writable instruction. ModuleChain.Clone
	// splits repeated slots, but custom composites can preserve sharing.
	seen := make(map[*modules.Predict]bool)
	for _, root := range slices.Sorted(maps.Keys(program.Modules)) {
		start := len(targets)
		walkModule(program.Modules[root], func(module core.Module) {
			if p, ok := module.(*modules.Predict); ok && !seen[p] {
				seen[p] = true
				targets = append(targets, instructionTarget{root, p})
			}
		})
		// Never shadow a top-level module called, for example, "route[1]".
		for i, suffix := start+1, 1; i < len(targets); suffix++ {
			name := fmt.Sprintf("%s[%d]", root, suffix)
			if _, taken := program.Modules[name]; !taken {
				targets[i].name = name
				i++
			}
		}
	}
	return targets
}

func walkModule(module core.Module, visit func(core.Module)) {
	visit(module)
	if composite, ok := module.(core.SubModuleProvider); ok {
		for _, child := range composite.GetSubModules() {
			walkModule(child, visit)
		}
	}
}

type mutationScope int

const (
	predictorLeaves mutationScope = iota
	// SetLLM can propagate from a teacher root through every child.
	entireModuleTree
)

// Equal values aren't evidence of aliasing, and distinct zero-sized objects
// may have the same address. Only nonzero-sized pointers identify instances.
func modulePointers(program core.Program, scope mutationScope) map[core.Module]string {
	pointers := make(map[core.Module]string)
	for root, module := range program.Modules {
		walkModule(module, func(m core.Module) {
			if _, ok := m.(*modules.Predict); scope == predictorLeaves && !ok {
				return
			}
			if v := reflect.ValueOf(m); v.Kind() == reflect.Pointer && !v.IsNil() && v.Type().Elem().Size() != 0 {
				pointers[m] = root
			}
		})
	}
	return pointers
}

func namedPredictors(program core.Program) map[string]*modules.Predict {
	predictors := make(map[string]*modules.Predict)
	for _, target := range instructionTargets(program) {
		predictors[target.name] = target.Predict
	}
	return predictors
}

func predictorNames(targets []instructionTarget) map[core.Module]string {
	names := make(map[core.Module]string)
	for _, target := range targets {
		names[target.Predict] = target.name
	}
	return names
}

// Project against the call's fields, including any added by a ReAct step.
func demonstration(call predtrace.Call) (core.Example, bool) {
	demo := core.Example{Inputs: map[string]any{}, Outputs: map[string]any{}}
	for _, field := range call.Signature.Inputs {
		if value := call.Inputs[field.Name]; value != nil {
			demo.Inputs[field.Name] = value
		} else if field.IsRequired() {
			return core.Example{}, false
		}
	}
	for _, field := range call.Signature.Outputs {
		if value := call.Outputs[field.Name]; value != nil {
			demo.Outputs[field.Name] = value
		} else if field.IsRequired() {
			return core.Example{}, false
		}
	}
	return demo, true
}
