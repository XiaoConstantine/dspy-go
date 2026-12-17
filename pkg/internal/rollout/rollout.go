// Package rollout marks the predictor calls of one stochastic optimizer trial,
// like DSPy's lm.copy(rollout_id=r, temperature=1.0).
package rollout

import (
	"context"

	"github.com/XiaoConstantine/dspy-go/pkg/core"
)

type key struct{}

// With marks trial id. Predict applies its temperature and rollout ID over
// module defaults, leaving explicit per-call options in control.
func With(ctx context.Context, id int) context.Context {
	return context.WithValue(ctx, key{}, id)
}

// ID reports the trial ctx belongs to.
func ID(ctx context.Context) (int, bool) {
	id, ok := ctx.Value(key{}).(int)
	return id, ok
}

// Option returns the options a predictor applies after its own defaults and
// before options passed to the call, or nil outside a trial.
func Option(ctx context.Context) core.Option {
	id, ok := ID(ctx)
	if !ok {
		return nil
	}
	return core.WithGenerateOptions(core.WithTemperature(1), core.WithRolloutID(id))
}
