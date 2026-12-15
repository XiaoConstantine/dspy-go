package optimizers

import (
	"context"
	"fmt"
	"maps"
	"slices"

	"github.com/XiaoConstantine/dspy-go/pkg/core"
	"github.com/XiaoConstantine/dspy-go/pkg/errors"
	"github.com/XiaoConstantine/dspy-go/pkg/internal/predtrace"
	"github.com/XiaoConstantine/dspy-go/pkg/logging"
	"github.com/sourcegraph/conc/pool"
)

type BootstrapFewShot struct {
	Metric          func(example map[string]any, prediction map[string]any, ctx context.Context) bool
	MaxBootstrapped int
	// MetricThreshold is the score a prediction needs in CompileWithScorer to
	// become a demonstration. Zero means unset and keeps every prediction that
	// scores above zero, so a threshold of exactly zero cannot be expressed; a
	// negative threshold also keeps predictions that score zero.
	MetricThreshold float64

	// EvalPolicy limits the teacher's output errors: compilation stops once
	// more than EvalPolicy.MaxErrors teacher runs end in one. FailureScore is
	// not used, because a failed teacher run yields no demonstration either
	// way. NewBootstrapFewShot installs DefaultEvalPolicy; the zero value stops
	// compilation at the first such run.
	EvalPolicy EvalPolicy
}

var _ core.ScorerCompiler = (*BootstrapFewShot)(nil)

func NewBootstrapFewShot(metric func(example map[string]any, prediction map[string]any, ctx context.Context) bool, maxBootstrapped int) *BootstrapFewShot {
	return &BootstrapFewShot{
		Metric:          metric,
		MaxBootstrapped: maxBootstrapped,
		EvalPolicy:      DefaultEvalPolicy(),
	}
}

// Compile implements the core.Optimizer interface.
func (b *BootstrapFewShot) Compile(ctx context.Context, program core.Program, dataset core.Dataset, metric core.Metric) (core.Program, error) {
	// Convert core.Dataset to trainset format
	var trainset, inputs []map[string]any
	dataset.Reset()
	for {
		example, hasNext := dataset.Next()
		if !hasNext {
			break
		}
		// Combine inputs and outputs into a single map for compatibility
		trainExample := make(map[string]any)
		for k, v := range example.Inputs {
			trainExample[k] = v
		}
		for k, v := range example.Outputs {
			trainExample[k] = v
		}
		trainset = append(trainset, trainExample)
		inputs = append(inputs, example.Inputs)
	}

	// Use program as both student and teacher (self-improvement)
	return b.compileInternal(ctx, program, program, trainset, inputs, b.metricKeeps(trainset))
}

// CompileWithScorer bootstraps demonstrations from materialized, read-only
// examples, using program as its own teacher. A teacher prediction becomes a
// demonstration when scorer scores it at MetricThreshold or above (above zero
// when the threshold is unset); one the scorer cannot score is not kept. An
// example the teacher fails on is skipped, and compiling fails only when
// every teacher call fails. Each predictor of the program, including one
// nested in a module such as ChainOfThought, gets demonstrations of its own
// inputs and outputs in the kept runs; they replace its existing ones.
// Passing runs keep training order even when an adapter retries with JSON.
// CompileWithScorer calls scorer from up to core.GetConcurrencyLevel goroutines at once and
// ignores the constructor metric.
func (b *BootstrapFewShot) CompileWithScorer(ctx context.Context, program core.Program, examples []core.Example, scorer core.Scorer) (core.Program, error) {
	if scorer == nil {
		return program, errors.New(errors.InvalidInput, "BootstrapFewShot requires a scorer")
	}
	// The teacher must not see the expected outputs: it would copy the answer
	// and every run would be kept as a demonstration.
	inputs := make([]map[string]any, len(examples))
	for i, example := range examples {
		inputs[i] = example.Inputs
	}
	keep := func(ctx context.Context, index int, prediction map[string]any) bool {
		score, err := scorer.Score(ctx, examples[index], prediction)
		if err != nil {
			logging.GetLogger().Warn(ctx, "BootstrapFewShot: scorer failed: %v", err)
			return false
		}
		if b.MetricThreshold == 0 {
			return score > 0
		}
		return score >= b.MetricThreshold
	}
	return b.compileInternal(ctx, program, program, inputs, inputs, keep)
}

// CompileLegacy provides backward compatibility for the old interface.
func (b *BootstrapFewShot) CompileLegacy(ctx context.Context, student, teacher core.Program, trainset []map[string]any) (core.Program, error) {
	return b.compileInternal(ctx, student, teacher, trainset, nil, b.metricKeeps(trainset))
}

// metricKeeps decides with the constructor metric.
func (b *BootstrapFewShot) metricKeeps(trainset []map[string]any) func(context.Context, int, map[string]any) bool {
	return func(ctx context.Context, index int, prediction map[string]any) bool {
		return b.Metric(trainset[index], prediction, ctx)
	}
}

// bootstrapRun is one teacher run the metric kept: the example, the program's
// prediction, and the last call of each teacher predictor by name.
type bootstrapRun struct {
	example    map[string]any
	prediction map[string]any
	calls      map[string]core.Example
}

// compileInternal bootstraps demonstrations for student from teacher runs.
// keep reports whether the teacher's run on trainset[index] is kept. The
// teacher runs on inputs[index], which holds no expected outputs; inputs is nil
// for CompileLegacy, whose trainset maps do not separate the two. Each
// student predictor gets one demonstration per kept run, built from what the
// teacher predictor of the same name received and returned in that run.
func (b *BootstrapFewShot) compileInternal(ctx context.Context, student, teacher core.Program, trainset, inputs []map[string]any, keep func(ctx context.Context, index int, prediction map[string]any) bool) (core.Program, error) {
	compiledStudent, err := cloneForOptimization(student, predictorLeaves)
	if err != nil {
		return student, err
	}
	teacherLLM := core.GetTeacherLLM()
	scope := predictorLeaves
	if teacherLLM != nil {
		scope = entireModuleTree
	}
	teacher, err = cloneForOptimization(teacher, scope)
	if err != nil {
		return student, err
	}
	// Start from a student without demonstrations, so compiling an already
	// compiled program bootstraps again instead of counting its old demos.
	predictors := namedPredictors(compiledStudent)
	names := slices.Sorted(maps.Keys(predictors))
	for _, predictor := range predictors {
		predictor.SetDemos(nil)
	}
	// A student predictor learns from the teacher predictor of the same name.
	// Two single-predictor programs pair up whatever their module names.
	teacherNames := slices.Sorted(maps.Keys(namedPredictors(teacher)))
	teacherName := func(name string) string { return name }
	if len(names) == 1 && len(teacherNames) == 1 {
		teacherName = func(string) string { return teacherNames[0] }
	} else if !slices.Equal(names, teacherNames) {
		return student, errors.New(errors.InvalidInput, fmt.Sprintf("BootstrapFewShot: student predictors %v and teacher predictors %v must have the same names", names, teacherNames))
	}
	if ctx == nil {
		ctx = context.Background()
	}
	ctx = core.WithExecutionState(ctx)
	ctx, span := core.StartSpan(ctx, "Compilation")

	defer core.EndSpan(ctx)

	// Walk the trainset in order, one batch of concurrent teacher calls at a
	// time, until enough runs are kept. Stopping at the first
	// MaxBootstrapped examples would return too few demonstrations whenever
	// some of them fail the metric.
	var runs []bootstrapRun
	var teacherErr error
	teacherSucceeded := false
	outputErrors := newOutputErrorBudget(b.EvalPolicy)
	batchSize := max(core.GetConcurrencyLevel(), 1)
	for start := 0; start < len(trainset) && len(runs) < b.MaxBootstrapped; start += batchSize {
		batch := trainset[start:min(start+batchSize, len(trainset))]
		kept := make([]*bootstrapRun, len(batch))
		errs := make([]error, len(batch))
		p := pool.New().WithMaxGoroutines(batchSize)
		for i, ex := range batch {
			if inputs != nil {
				ex = inputs[start+i]
			}
			p.Go(func() {
				exampleCtx, exampleSpan := core.StartSpan(ctx, "Example")
				defer core.EndSpan(exampleCtx)

				exampleSpan.WithAnnotation("Example", ex)
				prediction, calls, err := predictWithTeacher(exampleCtx, teacher, teacherLLM, ex)
				if err != nil {
					exampleSpan.WithError(err)
					errs[i] = err
					return
				}
				exampleSpan.WithAnnotation("prediction", prediction)

				if keep(exampleCtx, start+i, prediction) && len(calls) > 0 {
					kept[i] = &bootstrapRun{example: ex, prediction: prediction, calls: calls}
				}
			})
		}
		p.Wait()

		// A cancelled run has scored only part of the trainset; report it instead
		// of returning the demonstrations that happened to finish.
		if err := ctx.Err(); err != nil {
			span.WithError(err)
			return compiledStudent, fmt.Errorf("error during compilation: %w", err)
		}
		// A failed teacher call yields no demonstration; the walk continues.
		for i, err := range errs {
			if err == nil {
				teacherSucceeded = true
				continue
			}
			logging.GetLogger().Warn(ctx, "BootstrapFewShot: teacher failed on example %d: %v", start+i, err)
			if teacherErr == nil {
				teacherErr = err
			}
			outputErrors.record(err)
		}
		if err := outputErrors.exceeded(); err != nil {
			span.WithError(err)
			return compiledStudent, fmt.Errorf("error during compilation: %w", err)
		}
		for _, run := range kept {
			if run != nil && len(runs) < b.MaxBootstrapped {
				runs = append(runs, *run)
			}
		}
	}
	// A teacher that never works is a broken setup, not a hard example.
	if teacherErr != nil && !teacherSucceeded {
		span.WithError(teacherErr)
		return compiledStudent, fmt.Errorf("error during compilation: every teacher call failed: %w", teacherErr)
	}

	for _, run := range runs {
		demoCtx, demoSpan := core.StartSpan(ctx, "AddDemonstrations")
		demoSpan.WithAnnotation("demo_inputs", run.example)
		demoSpan.WithAnnotation("demo_outputs", run.prediction)
		for _, name := range names {
			predictor := predictors[name]
			demo, ok := run.calls[teacherName(name)]
			if !ok {
				continue
			}
			predictor.SetDemos(append(predictor.GetDemos(), demo))
			demoSpan.WithAnnotation("added_to_module", name)
		}
		core.EndSpan(demoCtx)
	}

	span.WithAnnotation("compiledStudent", compiledStudent)
	return compiledStudent, nil
}

// predictWithTeacher runs a clone of teacher on example. It returns the
// program's prediction and the last successful call of each predictor by name.
func predictWithTeacher(ctx context.Context, teacher core.Program, teacherLLM core.LLM, example map[string]any) (map[string]any, map[string]core.Example, error) {
	// Clone the teacher program; a configured teacher LLM replaces its modules' LLMs.
	teacherClone := teacher.Clone()
	nameOf := predictorNames(instructionTargets(teacherClone))
	if teacherLLM != nil {
		for _, module := range teacherClone.Modules {
			module.SetLLM(teacherLLM)
		}
		// Custom composites need not forward SetLLM to their children.
		for predictor := range nameOf {
			predictor.SetLLM(teacherLLM)
		}
	}
	ctx, span := core.StartSpan(ctx, "TeacherPrediction")
	defer core.EndSpan(ctx)

	ctx, collected := predtrace.Collect(ctx, nameOf)
	span.WithAnnotation("Example", example)
	outputs, err := teacherClone.Execute(ctx, example)
	if err != nil {
		span.WithError(err)
		return nil, nil, err
	}

	span.WithAnnotation("outputs", outputs)
	calls := collected()
	if len(calls) == 0 && len(nameOf) == 1 {
		// A single-target teacher may answer directly without invoking Predict.
		for p, name := range nameOf {
			calls = append(calls, predtrace.Call{Name: name, Signature: p.GetSignature(), Inputs: example, Outputs: outputs})
		}
	}
	demos := make(map[string]core.Example)
	for _, call := range calls {
		if demo, ok := demonstration(call); ok {
			demos[call.Name] = demo
		}
	}
	return outputs, demos, nil
}
