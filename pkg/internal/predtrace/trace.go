// Package predtrace captures successful predictor calls for demonstration selection.
package predtrace

import (
	"context"
	"maps"
	"slices"
	"sync"

	"github.com/XiaoConstantine/dspy-go/pkg/core"
)

type Call struct {
	Name            string
	Signature       core.Signature
	Inputs, Outputs map[string]any
}

type key struct{}
type trace struct {
	names map[core.Module]string
	mu    sync.Mutex
	calls []Call
}

// Collect isolates one example. Concurrent calls arrive in completion order
// unless the enclosing module commits child traces in a defined order.
func Collect(ctx context.Context, names map[core.Module]string) (context.Context, func() []Call) {
	t := &trace{names: names}
	return context.WithValue(ctx, key{}, t), func() []Call {
		t.mu.Lock()
		defer t.mu.Unlock()
		return slices.Clone(t.calls)
	}
}

// Child buffers a branch until its caller chooses to commit it.
func Child(ctx context.Context) (context.Context, func()) {
	parent, _ := ctx.Value(key{}).(*trace)
	if parent == nil {
		return ctx, func() {}
	}
	child, calls := Collect(ctx, parent.names)
	return child, func() {
		parent.mu.Lock()
		defer parent.mu.Unlock()
		parent.calls = append(parent.calls, calls()...)
	}
}

// Record snapshots inputs before middleware runs and outputs after it returns.
// The effective module may be a call-local copy with extra fields (ReAct).
func Record(ctx context.Context, predictor, effective core.Module, inputs map[string]any) func(map[string]any, error) {
	t, _ := ctx.Value(key{}).(*trace)
	if t == nil {
		return nil
	}
	name, ok := t.names[predictor]
	if !ok {
		return nil
	}
	sig, in := effective.GetSignature(), maps.Clone(inputs)
	return func(outputs map[string]any, err error) {
		if err == nil {
			t.mu.Lock()
			defer t.mu.Unlock()
			t.calls = append(t.calls, Call{Name: name, Signature: sig, Inputs: in, Outputs: maps.Clone(outputs)})
		}
	}
}
