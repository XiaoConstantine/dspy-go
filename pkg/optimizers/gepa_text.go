package optimizers

import (
	"context"
	"fmt"
	"slices"
	"strconv"
	"strings"

	"github.com/XiaoConstantine/dspy-go/pkg/core"
)

// TextResult reports one evaluation. Score is the search objective.
// Example and Outputs are the evidence visible to reflection and
// feedback; the original user value need not be serializable or prompt-safe.
// GEPA assigns the optional trace to the candidate being evaluated.
type TextResult struct {
	Score   float64
	Example core.Example
	Outputs map[string]any
	Trace   *ExecutionTrace
}

// SearchTexts optimizes named texts against read-only examples. It uses the
// supplied validation slice (training set if empty), not GEPAConfig's program
// split. Each position is a distinct case, even when two inputs look alike.
// evaluate may run concurrently. It receives a private copy of the texts;
// errors count as failed cases and are not cached. Do not share g between runs.
func SearchTexts[E any](ctx context.Context, g *GEPA, seed map[string]string, train, validation []E,
	evaluate func(context.Context, map[string]string, E) (TextResult, error),
) (map[string]string, error) {
	if evaluate == nil || len(seed) == 0 {
		return nil, fmt.Errorf("optimizers: text search requires seed texts and an evaluator")
	}
	for name := range seed {
		if name == "" || strings.TrimSpace(name) != name {
			return nil, fmt.Errorf("optimizers: invalid text name %q", name)
		}
	}
	if err := g.startRun(); err != nil {
		return nil, err
	}
	examples := slices.Concat(train, validation)
	adapter := &gepaEvaluationAdapter{batch: make([]gepaInput, len(examples))}
	for i := range examples {
		adapter.batch[i] = gepaInput{key: strconv.Itoa(i), index: i}
	}
	adapter.bind = func(texts map[string]string) gepaEvaluator {
		return func(ctx context.Context, i int) (TextResult, error) {
			return evaluate(ctx, cloneComponentTexts(texts), examples[i])
		}
	}
	if err := g.search(ctx, cloneComponentTexts(seed), adapter, len(train)); err != nil {
		return nil, err
	}
	best, _, _ := g.bestCandidateForApplication()
	if best == nil {
		return nil, fmt.Errorf("optimizers: text search produced no evaluated candidate")
	}
	return cloneCandidateComponentTexts(best), nil
}
