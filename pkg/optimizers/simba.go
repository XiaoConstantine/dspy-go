package optimizers

import (
	"context"
	stderrors "errors"
	"fmt"
	"math"
	"math/rand"
	"slices"
	"sync"
	"time"

	"github.com/XiaoConstantine/dspy-go/pkg/core"
	"github.com/XiaoConstantine/dspy-go/pkg/errors"
	"github.com/XiaoConstantine/dspy-go/pkg/internal/rollout"
	"github.com/XiaoConstantine/dspy-go/pkg/logging"
	"github.com/sourcegraph/conc/pool"
)

// SIMBAConfig configures SIMBA. Its fields mean what the same arguments of
// DSPy 3.5.0's SIMBA mean.
type SIMBAConfig struct {
	// BatchSize is the minibatch size, capped at the dataset size. Default: 32.
	BatchSize int `json:"batch_size"`
	// MaxSteps is the number of minibatch steps. Default: 8.
	MaxSteps int `json:"max_steps"`
	// NumCandidates is the number of rollouts per minibatch example, the size
	// of the parent pool, and one less than the proposals per step and the
	// programs validated at the end. Default: 6.
	NumCandidates int `json:"num_candidates"`
	// SamplingTemperature is the softmax temperature for sampling parents,
	// for rollouts and for proposals. Zero always takes the best. Default: 0.2.
	SamplingTemperature float64 `json:"sampling_temperature"`
	// MaxDemos sets how fast proposals drop demonstrations. Zero disables
	// demo proposals, but proposals still drop demonstrations. Default: 4.
	MaxDemos int `json:"max_demos"`
	// LLMConcurrency caps program runs in flight; zero is unlimited.
	LLMConcurrency int `json:"llm_concurrency"`
}

// SIMBAState reports optimization progress.
type SIMBAState struct {
	CurrentStep int
	// BestScore and BestProgram are the best full-dataset result validated so
	// far. An invalid score clears both without discarding the step log.
	BestScore      float64
	BestProgram    core.Program
	PerformanceLog []StepResult
	StartTime      time.Time
}

// StepResult summarizes one minibatch step.
type StepResult struct {
	Step      int `json:"step"`
	BatchSize int `json:"batch_size"`
	// RolloutScore is the mean score of the step's usable rollouts.
	RolloutScore float64 `json:"rollout_score"`
	// CandidateScores includes only eligible proposals, in proposal order.
	CandidateScores []float64     `json:"candidate_scores"`
	Duration        time.Duration `json:"duration"`
}

// SIMBA implements DSPy 3.5.0's Stochastic Introspective Mini-Batch Ascent.
//
// Each step takes the next minibatch of a shuffled epoch and runs every
// example NumCandidates times, each run with its own parent sampled from the
// best programs plus the baseline. Predict applies temperature 1 and rollout
// IDs 0..NumCandidates-1 after module defaults and before per-call options.
// The examples whose runs differ most then drive up to
// NumCandidates+1 proposals: from a sampled parent, drop demonstrations, then
// either append each predictor's last call from the best run as a demo or ask
// the prompt model for advice and append it to every predictor it names. All
// proposals are scored on the minibatch at deployment settings. Eligible ones
// join the pool; the first best wins. After the last step the baseline and
// evenly spaced winners are scored on the full dataset, and the best is
// returned.
//
// A negative or nonfinite score stops compilation. Failed runs never supply
// evidence. They count as zero when ranking programs, but a program
// without a single valid score is ineligible. A step without usable rollouts
// or a final pass without an eligible program returns an error. Cancellation
// returns the best completed validation so far, or the original program.
type SIMBA struct {
	config SIMBAConfig

	// promptModel writes feedback; nil uses the teacher, then the default LLM.
	promptModel core.PromptModel

	state  *SIMBAState
	logger *logging.Logger
	rng    *rand.Rand
	search *simbaSearch

	// Set per compile, under compileGate: whether the full-dataset pass may
	// run concurrently when LLMConcurrency is unset.
	concurrentFullEvaluation bool

	compileGate chan struct{}
	mu          sync.RWMutex
}

var (
	_ core.Optimizer        = (*SIMBA)(nil)
	_ core.ExamplesCompiler = (*SIMBA)(nil)
	_ core.ScorerCompiler   = (*SIMBA)(nil)
)

// SIMBAOption defines functional options for SIMBA configuration.
type SIMBAOption func(*SIMBA)

// WithSIMBABatchSize sets the minibatch size.
func WithSIMBABatchSize(size int) SIMBAOption {
	return func(s *SIMBA) { s.config.BatchSize = size }
}

// WithSIMBAMaxSteps sets the number of minibatch steps.
func WithSIMBAMaxSteps(steps int) SIMBAOption {
	return func(s *SIMBA) { s.config.MaxSteps = steps }
}

// WithSIMBANumCandidates sets DSPy's num_candidates: rollouts per example and
// parent pool size, with up to one more proposal per step. Compile rejects
// values below 1.
func WithSIMBANumCandidates(num int) SIMBAOption {
	return func(s *SIMBA) { s.config.NumCandidates = num }
}

// WithSamplingTemperature sets the softmax temperature for sampling parents.
// Zero always chooses the highest mean score.
func WithSamplingTemperature(temperature float64) SIMBAOption {
	return func(s *SIMBA) { s.config.SamplingTemperature = temperature }
}

// WithSIMBAMaxDemos sets DSPy's max_demos. Zero disables demo proposals,
// so search requires a teacher or default LLM for advice.
func WithSIMBAMaxDemos(count int) SIMBAOption {
	return func(s *SIMBA) { s.config.MaxDemos = max(0, count) }
}

// WithLLMConcurrency caps the program runs in flight; zero is unlimited.
func WithLLMConcurrency(concurrency int) SIMBAOption {
	return func(s *SIMBA) { s.config.LLMConcurrency = concurrency }
}

// NewSIMBA creates a SIMBA optimizer with DSPy 3.5.0's defaults.
func NewSIMBA(opts ...SIMBAOption) *SIMBA {
	s := &SIMBA{
		config: SIMBAConfig{
			BatchSize:           32,
			MaxSteps:            8,
			NumCandidates:       6,
			SamplingTemperature: 0.2,
			MaxDemos:            4,
		},
		state:       &SIMBAState{PerformanceLog: []StepResult{}, StartTime: time.Now()},
		logger:      logging.GetLogger(),
		rng:         rand.New(rand.NewSource(time.Now().UnixNano())),
		compileGate: make(chan struct{}, 1),
	}
	for _, opt := range opts {
		opt(s)
	}
	return s
}

// Compile implements the legacy cursor-based Optimizer API. It materializes
// the dataset once before entering the optimizer.
func (s *SIMBA) Compile(ctx context.Context, program core.Program, dataset core.Dataset, metric core.Metric) (core.Program, error) {
	ctx = normalizeSIMBAContext(ctx)
	if err := s.acquireCompile(ctx); err != nil {
		return program, err
	}
	defer s.releaseCompile()

	scorer := core.MetricScorer(metric)
	ctx, err := s.prepareCompile(ctx, scorer)
	if err != nil {
		return program, err
	}
	s.concurrentFullEvaluation = false
	examples, err := core.MaterializeDatasetContext(ctx, dataset)
	if err != nil {
		return program, fmt.Errorf("failed to materialize dataset: %w", err)
	}
	return s.compileExamples(ctx, program, examples, scorer)
}

// CompileExamples optimizes a program from materialized, read-only examples.
func (s *SIMBA) CompileExamples(ctx context.Context, program core.Program, examples []core.Example, metric core.Metric) (core.Program, error) {
	return s.compileScored(ctx, program, examples, core.MetricScorer(metric), false)
}

// CompileWithScorer optimizes a program from materialized, read-only examples. It
// calls scorer concurrently, bounded by LLMConcurrency. Unlike Compile, it also
// scores the full dataset concurrently when LLMConcurrency is unset, with up to
// BatchSize*NumCandidates program calls in flight. Unscorable examples count
// as zero in the mean and cannot supply demonstrations or feedback.
func (s *SIMBA) CompileWithScorer(ctx context.Context, program core.Program, examples []core.Example, scorer core.Scorer) (core.Program, error) {
	return s.compileScored(ctx, program, examples, scorer, true)
}

func (s *SIMBA) compileScored(ctx context.Context, program core.Program, examples []core.Example, scorer core.Scorer, concurrentFullEvaluation bool) (core.Program, error) {
	ctx = normalizeSIMBAContext(ctx)
	if err := s.acquireCompile(ctx); err != nil {
		return program, err
	}
	defer s.releaseCompile()

	ctx, err := s.prepareCompile(ctx, scorer)
	if err != nil {
		return program, err
	}
	s.concurrentFullEvaluation = concurrentFullEvaluation
	return s.compileExamples(ctx, program, examples, scorer)
}

func normalizeSIMBAContext(ctx context.Context) context.Context {
	if ctx == nil {
		return context.Background()
	}
	return ctx
}

func (s *SIMBA) acquireCompile(ctx context.Context) error {
	select {
	case s.compileGate <- struct{}{}:
		return nil
	case <-ctx.Done():
		return ctx.Err()
	}
}

func (s *SIMBA) releaseCompile() {
	<-s.compileGate
}

func (s *SIMBA) prepareCompile(ctx context.Context, scorer core.Scorer) (context.Context, error) {
	if err := ctx.Err(); err != nil {
		return ctx, err
	}
	if scorer == nil {
		return ctx, errors.New(errors.InvalidInput, "SIMBA requires a metric function")
	}
	if s.config.NumCandidates < 1 {
		return ctx, errors.New(errors.InvalidInput, "SIMBA requires at least 1 candidate")
	}
	if s.config.BatchSize < 1 {
		return ctx, errors.New(errors.InvalidInput, "SIMBA requires a batch size of at least 1")
	}
	if core.GetExecutionState(ctx) == nil {
		ctx = core.WithExecutionState(ctx)
	}
	s.mu.Lock()
	s.search = nil
	s.state = &SIMBAState{PerformanceLog: []StepResult{}, StartTime: time.Now()}
	s.mu.Unlock()
	return ctx, nil
}

func (s *SIMBA) compileExamples(ctx context.Context, program core.Program, examples []core.Example, scorer core.Scorer) (core.Program, error) {
	baseline, err := cloneForOptimization(program, predictorLeaves)
	if err != nil {
		return program, err
	}
	if len(examples) == 0 {
		return program, errors.New(errors.ValidationFailed, "dataset is empty")
	}
	ctx, span := core.StartSpan(ctx, "SIMBA.Compile")
	defer core.EndSpan(ctx)
	if s.promptModel == nil {
		// Resolve the caller's teacher once per compile, not once per optimizer.
		defer func() { s.promptModel = nil }()
		if teacher := core.GetTeacherLLM(); teacher != nil {
			s.promptModel = teacher
		} else if model := core.GetDefaultLLM(); model != nil {
			s.promptModel = model
		} else if s.config.MaxSteps > 0 {
			if s.config.MaxDemos == 0 {
				return program, errors.New(errors.InvalidInput, "SIMBA with demos disabled requires a teacher or default LLM for advice")
			}
			s.logger.Warn(ctx, "SIMBA has no teacher or default LLM; advice is unavailable")
		}
	}
	s.logger.Info(ctx, "Starting SIMBA: batch_size=%d, max_steps=%d, num_candidates=%d, max_demos=%d",
		s.config.BatchSize, s.config.MaxSteps, s.config.NumCandidates, s.config.MaxDemos)

	s.search = &simbaSearch{
		programs: []core.Program{baseline},
		scores:   []float64{0}, // The baseline samples at 0 until terminal validation.
		winners:  []simbaWinner{{pool: 0, step: -1}},
		order:    s.rng.Perm(len(examples)),
	}
	for step := range s.config.MaxSteps {
		if err := s.runStep(ctx, step, examples, scorer); err != nil {
			span.WithError(err)
			return program, err
		}
	}
	best, err := s.validateWinners(ctx, program, examples, scorer)
	if err != nil {
		span.WithError(err)
		return best, err
	}
	span.WithAnnotation("final_score", s.GetState().BestScore)
	return best, nil
}

func (s *SIMBA) runStep(ctx context.Context, step int, examples []core.Example, scorer core.Scorer) error {
	ctx, span := core.StartSpan(ctx, fmt.Sprintf("SIMBA.Step.%d", step))
	defer core.EndSpan(ctx)
	started := time.Now()
	s.mu.Lock()
	s.state.CurrentStep = step
	s.mu.Unlock()

	batch := s.search.nextBatch(s.rng, examples, s.config.BatchSize)
	// The pool is fixed until all proposals have been scored.
	parents, probabilities := s.parentDistribution()
	draw := func() core.Program {
		return s.search.programs[parents[simbaChoose(s.rng, probabilities)]].Clone()
	}
	runs, err := s.rollouts(ctx, draw, batch, scorer)
	if err != nil {
		span.WithError(err)
		return err
	}
	usable := usableScores(runs)
	buckets := simbaBuckets(runs, len(batch))
	candidates, err := s.propose(ctx, draw, buckets, usable)
	if err != nil {
		span.WithError(err)
		return err
	}
	candidates, scores, err := s.scoreCandidates(ctx, candidates, batch, scorer)
	if err != nil {
		span.WithError(err)
		return err
	}
	if len(candidates) > 0 {
		winner := 0
		for i, score := range scores {
			if score > scores[winner] {
				winner = i
			}
		}
		s.search.winners = append(s.search.winners, simbaWinner{pool: len(s.search.programs) + winner, step: step})
	}
	s.search.programs = append(s.search.programs, candidates...)
	s.search.scores = append(s.search.scores, scores...)
	var rolloutScore float64
	for _, score := range usable {
		rolloutScore += score / float64(len(usable))
	}
	s.mu.Lock()
	s.state.PerformanceLog = append(s.state.PerformanceLog, StepResult{
		Step: step, BatchSize: len(batch), RolloutScore: rolloutScore,
		CandidateScores: scores, Duration: time.Since(started),
	})
	s.mu.Unlock()
	return nil
}

// rollouts runs every batch example NumCandidates times. Rollout r runs each
// example on its own sampled parent at temperature 1 with rollout ID r. The
// result holds rollout r of example j at r*len(batch)+j.
func (s *SIMBA) rollouts(ctx context.Context, draw func() core.Program, batch []core.Example, scorer core.Scorer) ([]simbaRun, error) {
	jobs := make([]simbaJob, 0, s.config.NumCandidates*len(batch))
	for r := range s.config.NumCandidates {
		for _, example := range batch {
			jobs = append(jobs, simbaJob{program: draw(), example: example, rollout: r})
		}
	}
	runs, err := s.run(ctx, jobs, scorer, s.config.LLMConcurrency, "rollout")
	if err != nil {
		return nil, err
	}
	for _, run := range runs {
		if run.usable() {
			return runs, nil
		}
	}
	return nil, fmt.Errorf("SIMBA: no usable rollouts: %w", runs[0].err)
}

// scoreCandidates keeps only proposals with at least one scored example.
func (s *SIMBA) scoreCandidates(ctx context.Context, candidates []core.Program, batch []core.Example, scorer core.Scorer) ([]core.Program, []float64, error) {
	jobs := make([]simbaJob, 0, len(candidates)*len(batch))
	for _, candidate := range candidates {
		for _, example := range batch {
			jobs = append(jobs, simbaJob{program: candidate, example: example, rollout: -1})
		}
	}
	runs, err := s.run(ctx, jobs, scorer, s.config.LLMConcurrency, "proposal")
	if err != nil {
		return nil, nil, err
	}
	var eligible []core.Program
	var scores []float64
	for i, candidate := range candidates {
		score, err := simbaMean(runs[i*len(batch) : (i+1)*len(batch)])
		if err == nil {
			eligible = append(eligible, candidate)
			scores = append(scores, score)
		}
	}
	return eligible, scores, nil
}

// Keep failures in the denominator so failing on hard examples cannot help.
func simbaMean(runs []simbaRun) (float64, error) {
	var total float64
	valid := false
	for _, run := range runs {
		if run.usable() {
			total += run.score
			valid = true
		}
	}
	if !valid {
		return 0, runs[0].err
	}
	return total / float64(len(runs)), nil
}

type simbaJob struct {
	program core.Program
	example core.Example
	rollout int // -1 runs at deployment settings without a trace.
}

type simbaCall struct {
	name            string
	inputs, outputs map[string]any
}

type simbaRun struct {
	example    core.Example
	prediction map[string]any
	trace      []simbaCall
	score      float64
	err        error
}

// usable reports whether a run may supply demos, feedback, or percentiles.
func (r simbaRun) usable() bool {
	return r.err == nil && r.score >= 0 && !math.IsInf(r.score, 1)
}

var errSIMBAInvalidScore = stderrors.New("SIMBA requires a finite nonnegative score")

// run executes jobs, at most workers at a time, and returns their
// results in job order. It starts no job once ctx is done.
func (s *SIMBA) run(ctx context.Context, jobs []simbaJob, scorer core.Scorer, workers int, phase string) ([]simbaRun, error) {
	runs := make([]simbaRun, len(jobs))
	p := pool.New()
	if workers > 0 {
		p = p.WithMaxGoroutines(workers)
	}
	for i, job := range jobs {
		p.Go(func() {
			if err := ctx.Err(); err != nil {
				runs[i] = simbaRun{example: job.example, err: err}
				return
			}
			run := simbaRun{example: job.example}
			if job.rollout < 0 {
				run.prediction, run.err = job.program.Forward(ctx, job.example.Inputs)
			} else {
				run.prediction, run.trace, run.err = simbaTraceForward(rollout.With(ctx, job.rollout), job.program, job.example.Inputs)
			}
			if run.err == nil {
				run.score, run.err = scorer.Score(ctx, job.example, run.prediction)
			}
			if job.rollout < 0 {
				run.prediction = nil
			}
			if run.err != nil {
				s.logger.Debug(ctx, "SIMBA run failed: %v", run.err)
				run.prediction, run.trace, run.score = nil, nil, 0
			}
			runs[i] = run
		})
	}
	p.Wait()
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	failed := 0
	for _, run := range runs {
		if run.err != nil {
			failed++
		} else if !run.usable() {
			return nil, fmt.Errorf("%w, got %v during %s", errSIMBAInvalidScore, run.score, phase)
		}
	}
	if failed > 0 {
		s.logger.Warn(ctx, "SIMBA %s: %d of %d runs failed", phase, failed, len(runs))
	}
	return runs, nil
}

// validateWinners scores the baseline and evenly spaced step winners on the
// full dataset, in that order, skipping finalists with no valid scores.
// Cancellation returns the best completed finalist so far, or original.
func (s *SIMBA) validateWinners(ctx context.Context, original core.Program, examples []core.Example, scorer core.Scorer) (core.Program, error) {
	indices := simbaValidationIndices(len(s.search.winners)-1, s.config.NumCandidates+1)
	s.search.validated = indices
	best := original
	var firstErr error
	validated := false
	for _, index := range indices {
		program := s.search.programs[s.search.winners[index].pool]
		score, err := s.evaluateProgramOnExamples(ctx, program, examples, scorer)
		if ctx.Err() != nil {
			return best, ctx.Err()
		}
		if stderrors.Is(err, errSIMBAInvalidScore) {
			s.mu.Lock()
			s.state.BestScore, s.state.BestProgram = 0, core.Program{}
			s.mu.Unlock()
			return original, err
		}
		if err != nil {
			if firstErr == nil {
				firstErr = err
			}
			continue
		}
		s.mu.Lock()
		if !validated || score > s.state.BestScore {
			s.state.BestScore, s.state.BestProgram = score, program
			best = program
		}
		validated = true
		s.mu.Unlock()
	}
	if !validated {
		return original, fmt.Errorf("SIMBA: no usable validation scores: %w", firstErr)
	}
	return best, nil
}

// simbaValidationIndices picks DSPy's evenly spaced winners: round(i*M/(N-1))
// for i in 0..N-1, rounding halves to even as Python does, without repeats.
func simbaValidationIndices(m, n int) []int {
	var indices []int
	for i := range n {
		index := 0
		if m >= 1 && n > 1 {
			index = int(math.RoundToEven(float64(i*m) / float64(n-1)))
		}
		if !slices.Contains(indices, index) {
			indices = append(indices, index)
		}
	}
	return indices
}

func (s *SIMBA) evaluateProgramOnExamples(ctx context.Context, program core.Program, examples []core.Example, scorer core.Scorer) (float64, error) {
	// Honor LLMConcurrency like batch scoring does. Without one the pass stays
	// sequential, as it always was, unless the caller compiled with a Scorer;
	// then it is bounded by the burst one optimization step already issues.
	workers := s.config.LLMConcurrency
	if workers <= 0 && s.concurrentFullEvaluation {
		workers = s.config.BatchSize * s.config.NumCandidates
	}
	jobs := make([]simbaJob, len(examples))
	for i, example := range examples {
		jobs[i] = simbaJob{program: program, example: example, rollout: -1}
	}
	runs, err := s.run(ctx, jobs, scorer, max(1, workers), "validation")
	if err != nil {
		return 0, err
	}
	return simbaMean(runs)
}

// GetState returns the current optimization state (thread-safe).
func (s *SIMBA) GetState() SIMBAState {
	s.mu.RLock()
	defer s.mu.RUnlock()
	state := *s.state
	state.PerformanceLog = slices.Clone(state.PerformanceLog)
	return state
}

// GetConfig returns the current configuration.
func (s *SIMBA) GetConfig() SIMBAConfig {
	return s.config
}
