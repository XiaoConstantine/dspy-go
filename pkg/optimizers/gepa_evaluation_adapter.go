package optimizers

import (
	"context"
	"crypto/sha256"
	jsonv1 "encoding/json"
	jsonv2 "encoding/json/v2"
	stderrors "errors"
	"fmt"
	"math/rand"
	"strings"
	"sync"
	"sync/atomic"

	"github.com/XiaoConstantine/dspy-go/pkg/core"
	"github.com/XiaoConstantine/dspy-go/pkg/datasets"
	dspyerrors "github.com/XiaoConstantine/dspy-go/pkg/errors"
	"github.com/XiaoConstantine/dspy-go/pkg/logging"
	"github.com/sourcegraph/conc/pool"
)

// gepaEvaluationCase records the result and reflection evidence for one case.
type gepaEvaluationCase struct {
	key string
	TextResult
	Err              error
	Feedback         string
	FeedbackTarget   string
	FeedbackMetadata map[string]any
	TraceEvidence    []string
}

type gepaInput struct {
	key   string
	index int
}

// gepaCandidateEvaluation keeps cases in batch order regardless of completion order.
type gepaCandidateEvaluation struct {
	Candidate    *GEPACandidate
	Cases        []gepaEvaluationCase
	TotalScore   float64
	AverageScore float64
}

// A bound evaluator scores one candidate at an original dataset index, even
// when the search shuffles or subsets the batch.
type gepaEvaluator func(context.Context, int) (TextResult, error)

type gepaEvaluationAdapter struct {
	batch []gepaInput
	bind  func(map[string]string) gepaEvaluator
	// Legacy metrics and feedback callbacks must not overlap.
	callbacks *sync.Mutex
}

func (a gepaEvaluationAdapter) withBatch(batch []gepaInput) *gepaEvaluationAdapter {
	a.batch = batch
	return &a
}

// An unscorable prediction must be retried, but is not a program output error.
var errUnscored = stderrors.New("GEPA: scorer failed")

func newGEPAScorerAdapter(program core.Program, examples []core.Example, scorer core.Scorer, concurrentScoring bool) *gepaEvaluationAdapter {
	a := &gepaEvaluationAdapter{batch: make([]gepaInput, len(examples))}
	for i, example := range examples {
		a.batch[i] = gepaInput{key: exampleCacheKey(example), index: i}
	}
	if scorer == nil {
		return a
	}
	if !concurrentScoring {
		a.callbacks = new(sync.Mutex)
	}
	a.bind = func(texts map[string]string) gepaEvaluator {
		modified := applyComponentTexts(program, texts)
		return func(ctx context.Context, i int) (TextResult, error) {
			example := cloneEvaluationExample(examples[i])
			outputs, err := modified.Execute(ctx, example.Inputs)
			result := TextResult{Example: example, Outputs: outputs}
			if err != nil {
				return result, err
			}
			if a.callbacks != nil {
				a.callbacks.Lock()
				defer a.callbacks.Unlock()
			}
			result.Score, err = scorer.Score(ctx, example, outputs)
			if err != nil && ctx.Err() == nil {
				logging.GetLogger().Warn(ctx, "GEPA: scorer failed: %v", err)
				return result, errUnscored
			}
			return result, err
		}
	}
	return a
}

func newGEPAExampleDataset(examples []core.Example) core.Dataset {
	return datasets.NewSimpleDataset(examples)
}

// evaluationBatchForGeneration visits every training example once per epoch.
// The final batch may be smaller: padding it would overweight repeated cases.
// Deriving the shuffle from the epoch avoids coupling it to proposal RNG calls
// and lets a checkpoint reconstruct its batch without persisting a cursor.
func (g *GEPA) evaluationBatchForGeneration(examples []gepaInput, generation int) []gepaInput {
	if len(examples) == 0 {
		return nil
	}
	size := max(1, g.config.EvaluationBatchSize)
	batchesPerEpoch := 1 + (len(examples)-1)/size
	generation = max(0, generation)
	epoch := generation / batchesPerEpoch
	seed := g.config.RandomSeed
	if seed == 0 {
		seed = g.state.StartTime.UnixNano()
	}
	order := rand.New(rand.NewSource(seed + int64(epoch))).Perm(len(examples))
	start := (generation % batchesPerEpoch) * size
	end := start + min(size, len(examples)-start)
	batch := make([]gepaInput, 0, end-start)
	for _, index := range order[start:end] {
		batch = append(batch, examples[index])
	}
	return batch
}

func (g *GEPA) evaluateCandidateWithAdapter(ctx context.Context, candidate *GEPACandidate, adapter *gepaEvaluationAdapter) *gepaCandidateEvaluation {
	if adapter == nil {
		return &gepaCandidateEvaluation{Candidate: candidate}
	}

	result := &gepaCandidateEvaluation{
		Candidate: candidate,
		Cases:     make([]gepaEvaluationCase, 0, len(adapter.batch)),
	}

	if len(adapter.batch) == 0 || adapter.bind == nil {
		return result
	}

	// Share one working copy across this candidate's cases. A fully cached
	// batch never needs to clone the program.
	evaluator := sync.OnceValue(func() gepaEvaluator {
		return adapter.bind(cloneCandidateComponentTexts(candidate))
	})
	candidateCtx := context.WithValue(ctx, candidateIDKey, candidate.ID)
	cases := make([]gepaEvaluationCase, len(adapter.batch))
	ran := make([]bool, len(adapter.batch))
	var spent atomic.Int64

	// Program executions of one candidate run concurrently; results keep batch
	// order, so scores and reflection evidence do not depend on completion order.
	// Scoring and feedback calls overlap only when the adapter allows it.
	workers := pool.New().WithMaxGoroutines(max(g.config.ConcurrencyLevel, 1))
	// A batch can hold the same example twice. Run it once and share the
	// result: concurrent copies would all miss the cache and each spend a
	// metric call the budget reserved only once.
	first := make(map[string]int, len(adapter.batch))
	duplicateOf := make([]int, len(adapter.batch))
	for i, example := range adapter.batch {
		key := evaluationCaseCacheKey(candidate, example)
		if original, ok := first[key]; ok {
			duplicateOf[i] = original
			continue
		}
		first[key], duplicateOf[i] = i, -1
		workers.Go(func() {
			if ctx.Err() != nil {
				return
			}
			evalCase := gepaEvaluationCase{key: example.key}
			if cached := g.state.GetEvaluationCaseCache(key); cached != nil {
				evalCase = *cached
				if evalCase.Trace != nil && evalCase.Trace.CandidateID != candidate.ID {
					evalCase.Trace.CandidateID = candidate.ID
					g.state.AddTrace(evalCase.Trace)
				}
			} else {
				// Capture only traces emitted by this example, including internal
				// module calls whose inputs differ from the program's outer input.
				traces := &gepaCaseTraces{}
				caseCtx := context.WithValue(candidateCtx, caseTracesKey, traces)
				evalCase.TextResult, evalCase.Err = evaluator()(caseCtx, example.index)
				cacheable := evalCase.Err == nil
				if !cacheable {
					evalCase.Score = 0
					if evalCase.Err == errUnscored {
						evalCase.Err = nil
					}
				} else if evalCase.Score < 0 {
					logging.GetLogger().Warn(ctx, "GEPA: negative score %v counts as zero", evalCase.Score)
					evalCase.Score = 0
				}
				if evalCase.Trace != nil {
					trace := *evalCase.Trace
					trace.CandidateID = candidate.ID
					evalCase.Trace = &trace
					g.state.AddTraceContext(caseCtx, &trace)
				}
				evalCase.TraceEvidence = traces.evidence()
				if adapter.callbacks != nil {
					adapter.callbacks.Lock()
				}
				g.populateEvaluationCaseFeedback(ctx, candidate, &evalCase)
				if adapter.callbacks != nil {
					adapter.callbacks.Unlock()
				}
				spent.Add(1)
				if cacheable {
					g.state.UpsertEvaluationCaseCache(key, &evalCase)
				}
			}
			cases[i], ran[i] = evalCase, true
		})
	}
	workers.Wait()
	for i, original := range duplicateOf {
		if original >= 0 && ran[original] {
			cases[i], ran[i] = cases[original], true
			cases[i].Outputs = cloneStringAnyMap(cases[i].Outputs)
			cases[i].FeedbackMetadata = cloneStringAnyMap(cases[i].FeedbackMetadata)
			cases[i].TraceEvidence = append([]string(nil), cases[i].TraceEvidence...)
		}
	}

	policy := g.evalPolicy()
	budget := newOutputErrorBudget(policy)
	for i, evalCase := range cases {
		if !ran[i] {
			continue
		}
		switch {
		case evalCase.Err == nil:
			result.TotalScore += evalCase.Score
		case budget.record(evalCase.Err):
			result.TotalScore += policy.FailureScore
		}
		result.Cases = append(result.Cases, evalCase)
	}
	if err := budget.exceeded(); err != nil && g != nil {
		if stopRun := g.stopRun.Load(); stopRun != nil {
			(*stopRun)(err)
		}
	}
	spentMetricCalls := int(spent.Load())

	// A failed case counts as zero in the average; dropping it would let a
	// candidate that fails most examples outscore one that answers them all.
	if len(result.Cases) > 0 {
		result.AverageScore = result.TotalScore / float64(len(result.Cases))
	}
	if spentMetricCalls > 0 && g != nil && g.state != nil {
		g.state.AddMetricCalls(spentMetricCalls)
	}

	if g != nil && g.state != nil && candidate != nil {
		candidate.Fitness = result.AverageScore
		g.state.recordCandidateFitness(candidate)
	}

	return result
}

func (g *GEPA) populateEvaluationCaseFeedback(ctx context.Context, candidate *GEPACandidate, evalCase *gepaEvaluationCase) {
	if evalCase == nil {
		return
	}
	if g == nil || g.config == nil {
		return
	}
	if g.config.FeedbackEvaluator == nil && !g.config.AddFormatFailureAsFeedback {
		return
	}

	var feedback *GEPAFeedback
	if g.config.FeedbackEvaluator != nil {
		feedback = normalizeGEPAFeedback(g.config.FeedbackEvaluator.EvaluateFeedback(
			ctx,
			evalCase.Example.Outputs,
			evalCase.Outputs,
			&GEPAFeedbackContext{
				Candidate: candidate,
				Example:   cloneEvaluationExample(evalCase.Example),
				Outputs:   cloneStringAnyMap(evalCase.Outputs),
				Err:       evalCase.Err,
			},
		))
	}

	if evalCase.Err != nil && (g.config.AddFormatFailureAsFeedback || dspyerrors.IsOutputError(evalCase.Err)) {
		target := ""
		if feedback != nil {
			target = feedback.TargetComponent
		}
		if target == "" && candidate != nil {
			target = strings.TrimSpace(candidate.ModuleName)
		}

		failureFeedback := formatGEPAFailureFeedback(evalCase.Err)
		switch {
		case feedback == nil:
			feedback = &GEPAFeedback{
				Feedback:        failureFeedback,
				TargetComponent: target,
			}
		case feedback.Feedback == "":
			feedback.Feedback = failureFeedback
			if feedback.TargetComponent == "" {
				feedback.TargetComponent = target
			}
		default:
			feedback.Feedback = strings.TrimSpace(feedback.Feedback + "\n" + failureFeedback)
			if feedback.TargetComponent == "" {
				feedback.TargetComponent = target
			}
		}
	}

	feedback = normalizeGEPAFeedback(feedback)
	if feedback == nil {
		return
	}

	evalCase.Feedback = feedback.Feedback
	evalCase.FeedbackTarget = feedback.TargetComponent
	evalCase.FeedbackMetadata = cloneStringAnyMap(feedback.Metadata)
}

func cloneCachedEvaluationCase(cached *gepaEvaluationCase) *gepaEvaluationCase {
	if cached == nil {
		return nil
	}

	clone := *cached
	if cached.Trace != nil {
		trace := *cached.Trace
		clone.Trace = &trace
	}
	clone.Example = cloneEvaluationExample(cached.Example)
	clone.Outputs = cloneStringAnyMap(cached.Outputs)
	clone.FeedbackMetadata = cloneStringAnyMap(cached.FeedbackMetadata)
	clone.TraceEvidence = append([]string(nil), cached.TraceEvidence...)
	return &clone
}

func evaluationCaseCacheKey(candidate *GEPACandidate, example gepaInput) string {
	return candidateComponentCacheKey(candidate) + "|" + example.key
}

func candidateComponentCacheKey(candidate *GEPACandidate) string {
	return stableHashStringAnyMap(map[string]any{
		"component_texts": cloneCandidateComponentTexts(candidate),
	})
}

func exampleCacheKey(example core.Example) string {
	return stableHashStringAnyMap(map[string]any{
		"inputs":  example.Inputs,
		"outputs": example.Outputs,
	})
}

func stableHashStringAnyMap(value map[string]any) string {
	rendered, err := jsonv2.Marshal(value, jsonv1.DefaultOptionsV1(), jsonv2.Deterministic(true))
	if err != nil {
		return fmt.Sprintf("fallback:%v", value)
	}

	sum := sha256.Sum256(rendered)
	return fmt.Sprintf("%x", sum)
}

func cloneGEPACandidateEvaluation(evaluation *gepaCandidateEvaluation) *gepaCandidateEvaluation {
	if evaluation == nil {
		return nil
	}

	cloned := &gepaCandidateEvaluation{
		TotalScore:   evaluation.TotalScore,
		AverageScore: evaluation.AverageScore,
	}
	if evaluation.Candidate != nil {
		cloned.Candidate = CloneCandidate(evaluation.Candidate)
	}
	if len(evaluation.Cases) > 0 {
		cloned.Cases = make([]gepaEvaluationCase, len(evaluation.Cases))
		for i, evalCase := range evaluation.Cases {
			cloned.Cases[i] = *cloneCachedEvaluationCase(&evalCase)
		}
	}

	return cloned
}

func cloneEvaluationExamples(examples []core.Example) []core.Example {
	if len(examples) == 0 {
		return nil
	}

	cloned := make([]core.Example, len(examples))
	for i, example := range examples {
		cloned[i] = cloneEvaluationExample(example)
	}
	return cloned
}

func cloneEvaluationExample(example core.Example) core.Example {
	return core.Example{
		Inputs:  cloneStringAnyMap(example.Inputs),
		Outputs: cloneStringAnyMap(example.Outputs),
	}
}

func cloneStringAnyMap(values map[string]any) map[string]any {
	if len(values) == 0 {
		return nil
	}

	cloned := make(map[string]any, len(values))
	for key, value := range values {
		// This is intentionally a shallow value copy. Evaluation examples and
		// outputs currently hold scalar/string-like values, and reflection only
		// needs map isolation rather than recursive deep-copying.
		cloned[key] = value
	}

	return cloned
}

func formatGEPAFailureFeedback(err error) string {
	var pe *dspyerrors.ParseError
	if stderrors.As(err, &pe) {
		msg := "Structured output parse failure: " + strings.TrimSpace(pe.Error())
		if raw := strings.TrimSpace(pe.Raw); raw != "" {
			if len(raw) > 400 {
				raw = raw[:400] + "..."
			}
			msg += "\nRaw model reply:\n" + raw
		}
		return msg
	}
	return "Execution failure: " + strings.TrimSpace(err.Error())
}
func evaluationMatchesBatch(evaluation *gepaCandidateEvaluation, candidate *GEPACandidate, adapter *gepaEvaluationAdapter) bool {
	if evaluation == nil || adapter == nil || len(evaluation.Cases) != len(adapter.batch) {
		return false
	}
	if candidateComponentCacheKey(evaluation.Candidate) != candidateComponentCacheKey(candidate) {
		return false
	}
	for i, example := range adapter.batch {
		if evaluation.Cases[i].key != example.key {
			return false
		}
	}
	return true
}
