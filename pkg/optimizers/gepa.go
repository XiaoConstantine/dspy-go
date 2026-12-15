// Package optimizers implements the GEPA (Generative Evolutionary Prompt Adaptation) algorithm.
package optimizers

import (
	"context"
	"errors"
	"fmt"
	"maps"
	"math"
	"math/rand"
	"slices"
	"sort"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/XiaoConstantine/dspy-go/pkg/core"
	"github.com/XiaoConstantine/dspy-go/pkg/logging"
	"github.com/XiaoConstantine/dspy-go/pkg/utils"
)

// Context keys for GEPA state management.
type contextKey string

const (
	gepaStateKey   contextKey = "gepa_state"
	candidateIDKey contextKey = "current_candidate_id"
	caseTracesKey  contextKey = "current_case_traces"
)

const (
	objectiveSuccess        = "success"
	objectiveQuality        = "quality"
	objectiveEfficiency     = "efficiency"
	objectiveRobustness     = "robustness"
	objectiveGeneralization = "generalization"
	objectiveDiversity      = "diversity"
	objectiveInnovation     = "innovation"
)

const (
	componentSelectionRandom     = "random"
	componentSelectionRoundRobin = "round_robin"
	componentSelectionAll        = "all"
)

const gepaComponentSelectionCursorMetadataKey = "component_selection_cursor"

// DefaultMultiObjectiveWeights returns baseline weights for external diagnostic
// objectives. GEPA's parent selection does not use these weights.
func DefaultMultiObjectiveWeights() map[string]float64 {
	return map[string]float64{
		objectiveSuccess:        0.25,
		objectiveQuality:        0.20,
		objectiveEfficiency:     0.15,
		objectiveRobustness:     0.15,
		objectiveGeneralization: 0.15,
		objectiveDiversity:      0.05,
		objectiveInnovation:     0.05,
	}
}

// GEPAConfig contains configuration options for GEPA optimizer.
type GEPAConfig struct {
	// EvalPolicy is how candidate evaluations treat output errors.
	// DefaultGEPAConfig installs DefaultEvalPolicy; the zero value stops a run
	// at its first output error.
	EvalPolicy EvalPolicy `json:"eval_policy"`

	// Evolutionary parameters
	MaxGenerations int     `json:"max_generations"` // Safety cap including seed validation; default: 1000; 0 disables.
	MutationRate   float64 `json:"mutation_rate"`   // Per-selected-component proposal probability; default: 1.0

	// Selection parameters
	TournamentSize     int    `json:"tournament_size"`     // Default: 3
	SelectionStrategy  string `json:"selection_strategy"`  // Default: "adaptive_pareto"; both Pareto strategies sample per-example metric winners
	ComponentSelection string `json:"component_selection"` // Default: "round_robin" | "random" | "all"

	// Convergence parameters
	ConvergenceThreshold float64 `json:"convergence_threshold"` // No effect on Compile: any gain in best validation score resets stagnation. Default: 0.01
	StagnationLimit      int     `json:"stagnation_limit"`      // Optional attempted updates without improvement; default: 0 (disabled).

	// Performance parameters. Compile uses epoch-shuffled training minibatches
	// (the last batch may be smaller). Validation uses the explicit examples or
	// holdout below; with neither, it scores the full training set, not a batch.
	EvaluationBatchSize        int                   `json:"evaluation_batch_size"` // Default: 5
	ConcurrencyLevel           int                   `json:"concurrency_level"`     // Program executions run at once per evaluation; default: 3. Above 1 the program must be safe for concurrent use; Compile serializes metric and FeedbackEvaluator calls; CompileWithScorer runs them at this level too.
	ValidationSplit            float64               `json:"validation_split"`      // Default: 0.0 (no holdout)
	ValidationExamples         []core.Example        `json:"-"`
	RandomSeed                 int64                 `json:"random_seed"`           // Default: 0 (time-based)
	MaxMergeInvocations        int                   `json:"max_merge_invocations"` // Default: 5
	MaxMetricCalls             int                   `json:"max_metric_calls"`      // Default: 1000; 0 disables. Complete evaluations must fit the remaining budget.
	SkipPerfectScore           bool                  `json:"skip_perfect_score"`    // Default: true; skip proposals when every minibatch case reaches PerfectScore.
	PerfectScore               float64               `json:"perfect_score"`         // Default: 1.0; configure for the supplied metric's scale.
	ScoreThreshold             float64               `json:"score_threshold"`       // Default: 0.0 (disabled)
	MaxRuntime                 time.Duration         `json:"max_runtime"`           // Default: 0 (disabled)
	RunDir                     string                `json:"run_dir,omitempty"`
	StopCallbacks              []GEPAStopper         `json:"-"`
	FeedbackEvaluator          GEPAFeedbackEvaluator `json:"-"`
	AddFormatFailureAsFeedback bool                  `json:"add_format_failure_as_feedback"`

	// LLM parameters
	GenerationModel string   `json:"generation_model"` // Default: uses core.GetDefaultLLM()
	ReflectionModel string   `json:"reflection_model"` // Default: uses core.GetTeacherLLM()
	GenerationLLM   core.LLM `json:"-"`
	ReflectionLLM   core.LLM `json:"-"`
}

// DefaultGEPAConfig returns the default configuration for GEPA.
func DefaultGEPAConfig() *GEPAConfig {
	return &GEPAConfig{
		EvalPolicy:           DefaultEvalPolicy(),
		MaxGenerations:       1000,
		MutationRate:         1.0, // The single-candidate loop should attempt an update on every iteration
		TournamentSize:       3,
		SelectionStrategy:    "adaptive_pareto", // Sample per-example metric winners by coverage
		ComponentSelection:   componentSelectionRoundRobin,
		ConvergenceThreshold: 0.01,
		StagnationLimit:      0,
		EvaluationBatchSize:  5,
		ConcurrencyLevel:     3,
		ValidationSplit:      0.0,
		MaxMergeInvocations:  5,
		MaxMetricCalls:       1000,
		SkipPerfectScore:     true,
		PerfectScore:         1.0,
		ScoreThreshold:       0.0,
		MaxRuntime:           0,
	}
}

// GEPACandidate represents a single prompt candidate in the GEPA population.
type GEPACandidate struct {
	ID             string            `json:"id"`
	ModuleName     string            `json:"module_name"`
	Instruction    string            `json:"instruction"`
	ComponentTexts map[string]string `json:"component_texts,omitempty"`
	Demonstrations []core.Example    `json:"demonstrations"`
	Generation     int               `json:"generation"`
	Fitness        float64           `json:"fitness"`
	ParentIDs      []string          `json:"parent_ids"`
	CreatedAt      time.Time         `json:"created_at"`
	Metadata       map[string]any    `json:"metadata"`
}

func cloneComponentTexts(source map[string]string) map[string]string {
	if len(source) == 0 {
		return nil
	}

	cloned := make(map[string]string, len(source))
	for key, value := range source {
		cloned[key] = value
	}

	return cloned
}

func cloneCandidateComponentTexts(candidate *GEPACandidate) map[string]string {
	if candidate == nil {
		return nil
	}

	componentTexts := cloneComponentTexts(candidate.ComponentTexts)
	if moduleName := strings.TrimSpace(candidate.ModuleName); moduleName != "" {
		if componentTexts == nil {
			componentTexts = make(map[string]string, 1)
		}
		if _, exists := componentTexts[moduleName]; !exists {
			componentTexts[moduleName] = candidate.Instruction
		}
	}

	return componentTexts
}

func deriveBaseComponentTexts(base map[string]string, moduleName, instruction string) map[string]string {
	componentTexts := cloneComponentTexts(base)
	moduleName = strings.TrimSpace(moduleName)
	if moduleName == "" {
		return componentTexts
	}

	if componentTexts == nil {
		componentTexts = make(map[string]string, 1)
	}
	// GEPA candidates carry the full program instruction map. Mutations update
	// one selected component while preserving the rest of the candidate state.
	componentTexts[moduleName] = instruction
	return componentTexts
}

func deriveCandidateComponentTexts(candidate *GEPACandidate, moduleName, instruction string) map[string]string {
	return deriveBaseComponentTexts(cloneCandidateComponentTexts(candidate), moduleName, instruction)
}

func candidateInstructionForModule(candidate *GEPACandidate, moduleName string) string {
	if candidate == nil {
		return ""
	}

	moduleName = strings.TrimSpace(moduleName)
	if moduleName == "" {
		return ""
	}

	if instruction, exists := candidate.ComponentTexts[moduleName]; exists {
		return instruction
	}

	// Backward compatibility for callers that still construct candidates without
	// a populated ComponentTexts map.
	if candidate.ModuleName == moduleName {
		return candidate.Instruction
	}

	return ""
}

func componentTextsFromProgram(program core.Program) map[string]string {
	if len(program.Modules) == 0 {
		return nil
	}

	componentTexts := make(map[string]string, len(program.Modules))
	for _, target := range instructionTargets(program) {
		componentTexts[target.name] = target.GetSignature().Instruction
	}

	return componentTexts
}

func componentModuleNames(componentTexts map[string]string) []string {
	if len(componentTexts) == 0 {
		return nil
	}

	moduleNames := make([]string, 0, len(componentTexts))
	for moduleName := range componentTexts {
		moduleName = strings.TrimSpace(moduleName)
		if moduleName == "" {
			continue
		}
		moduleNames = append(moduleNames, moduleName)
	}
	sort.Strings(moduleNames)
	return moduleNames
}

// Population represents a generation of prompt candidates.
type Population struct {
	Candidates    []*GEPACandidate `json:"candidates"`
	Generation    int              `json:"generation"`
	BestFitness   float64          `json:"best_fitness"`
	BestCandidate *GEPACandidate   `json:"best_candidate"`
}

// ExecutionTrace tracks the execution of a module for reflection analysis.
type ExecutionTrace struct {
	CandidateID string         `json:"candidate_id"`
	ModuleName  string         `json:"module_name"`
	Inputs      map[string]any `json:"inputs"`
	Outputs     map[string]any `json:"outputs"`
	Error       error          `json:"error"`
	Duration    time.Duration  `json:"duration"`
	Success     bool           `json:"success"`
	Timestamp   time.Time      `json:"timestamp"`
	ContextData map[string]any `json:"context_data"`
}

// ReflectionResult contains the results of reflecting on a prompt candidate.
type ReflectionResult struct {
	CandidateID string    `json:"candidate_id"`
	Suggestions []string  `json:"suggestions"`
	Timestamp   time.Time `json:"timestamp"`
}

// ConvergenceStatus tracks convergence indicators for the optimization.
type ConvergenceStatus struct {
	StagnationCount int  `json:"stagnation_count"`
	IsConverged     bool `json:"is_converged"`
}

// CandidateMetrics tracks detailed metrics for each candidate.
type CandidateMetrics struct {
	TotalEvaluations int     `json:"total_evaluations"`
	SuccessCount     int     `json:"success_count"`
	AverageFitness   float64 `json:"average_fitness"`
	BestFitness      float64 `json:"best_fitness"`
}

// gepaValidationFrontierEntry records the tied-best validation-frontier
// programs for one validation example. CandidateID remains as a canonical
// representative for compatibility, while CandidateIDs preserves the full
// pruned tied-best set used for coverage-based selection.
type gepaValidationFrontierEntry struct {
	CaseIndex    int          `json:"case_index"`
	CandidateID  string       `json:"candidate_id,omitempty"`
	CandidateIDs []string     `json:"candidate_ids,omitempty"`
	Score        float64      `json:"score"`
	Example      core.Example `json:"example"`
}

// GEPAState tracks the complete state of GEPA optimization.
type GEPAState struct {
	CurrentGeneration        int                                  `json:"current_generation"`
	BestCandidate            *GEPACandidate                       `json:"best_candidate"`
	BestFitness              float64                              `json:"best_fitness"`
	BestValidationCandidate  *GEPACandidate                       `json:"best_validation_candidate,omitempty"`
	BestValidationFitness    float64                              `json:"best_validation_fitness"`
	PopulationHistory        []*Population                        `json:"population_history"`
	ReflectionHistory        []*ReflectionResult                  `json:"reflection_history"`
	ConvergenceStatus        *ConvergenceStatus                   `json:"convergence_status"`
	StartTime                time.Time                            `json:"start_time"`
	LastImprovement          time.Time                            `json:"last_improvement"`
	LastValidatedGeneration  int                                  `json:"last_validated_generation"`
	ExecutionTraces          map[string][]ExecutionTrace          `json:"-"` // Live evidence, never restored from checkpoints.
	CandidateMetrics         map[string]*CandidateMetrics         `json:"candidate_metrics"`
	ValidationFrontier       map[int]*gepaValidationFrontierEntry `json:"validation_frontier,omitempty"`
	ValidationCoverage       map[string]int                       `json:"validation_coverage,omitempty"`
	MergeInvocations         int                                  `json:"merge_invocations,omitempty"`
	PerformedMerges          map[string]bool                      `json:"performed_merges,omitempty"`
	MetricCalls              int                                  `json:"metric_calls,omitempty"`
	StopReason               string                               `json:"stop_reason,omitempty"`
	StopMetadata             map[string]any                       `json:"stop_metadata,omitempty"`
	candidateEvaluations     map[string]*gepaCandidateEvaluation
	candidateValidationEvals map[string]*gepaCandidateEvaluation
	evaluationCaseCache      map[string]*gepaEvaluationCase

	mu sync.RWMutex
}

// NewGEPAState creates a new GEPA optimization state.
func NewGEPAState() *GEPAState {
	return &GEPAState{
		CurrentGeneration:        0,
		BestFitness:              0.0,
		BestValidationFitness:    math.Inf(-1),
		PopulationHistory:        make([]*Population, 0),
		ReflectionHistory:        make([]*ReflectionResult, 0),
		StartTime:                time.Now(),
		LastImprovement:          time.Now(),
		LastValidatedGeneration:  -1,
		ExecutionTraces:          make(map[string][]ExecutionTrace),
		CandidateMetrics:         make(map[string]*CandidateMetrics),
		ValidationFrontier:       make(map[int]*gepaValidationFrontierEntry),
		ValidationCoverage:       make(map[string]int),
		PerformedMerges:          make(map[string]bool),
		candidateEvaluations:     make(map[string]*gepaCandidateEvaluation),
		candidateValidationEvals: make(map[string]*gepaCandidateEvaluation),
		evaluationCaseCache:      make(map[string]*gepaEvaluationCase),
		ConvergenceStatus:        &ConvergenceStatus{},
	}
}

// AddTrace adds an execution trace to the state. It does not attribute the
// trace to an example; use AddTraceContext for per-example reflection evidence.
func (s *GEPAState) AddTrace(trace *ExecutionTrace) {
	s.mu.Lock()
	defer s.mu.Unlock()

	key := fmt.Sprintf("%s-%s", trace.CandidateID, trace.ModuleName)
	s.ExecutionTraces[key] = append(s.ExecutionTraces[key], *trace)

	metrics := s.metricsFor(trace.CandidateID)
	metrics.TotalEvaluations++
	if trace.Success {
		metrics.SuccessCount++
	}
}

// AddTraceContext adds an execution trace and attributes it to the example
// being evaluated in ctx, so concurrently evaluated examples keep separate
// reflection evidence. Adapters that record their own traces should use it.
func (s *GEPAState) AddTraceContext(ctx context.Context, trace *ExecutionTrace) {
	s.AddTrace(trace)
	if traces, ok := ctx.Value(caseTracesKey).(*gepaCaseTraces); ok {
		traces.add(trace)
	}
}

// GetTracesForCandidate returns all execution traces for a specific candidate.
func (s *GEPAState) GetTracesForCandidate(candidateID string) []ExecutionTrace {
	s.mu.RLock()
	defer s.mu.RUnlock()

	traces := make([]ExecutionTrace, 0)
	for key, traceList := range s.ExecutionTraces {
		if strings.HasPrefix(key, candidateID+"-") {
			traces = append(traces, traceList...)
		}
	}

	return traces
}

// GetCandidateEvaluation returns the cached evaluation for a candidate from the
// latest evaluated generation.
func (s *GEPAState) GetCandidateEvaluation(candidateID string) *gepaCandidateEvaluation {
	if s == nil {
		return nil
	}

	s.mu.RLock()
	defer s.mu.RUnlock()
	return cloneGEPACandidateEvaluation(s.candidateEvaluations[candidateID])
}

// SetCandidateValidationEvaluations replaces the current validation-evaluation
// cache. Validation selection and final candidate choice consult this
// separately from minibatch/training evaluations.
func (s *GEPAState) SetCandidateValidationEvaluations(evaluations map[string]*gepaCandidateEvaluation) {
	if s == nil {
		return
	}

	var cloned map[string]*gepaCandidateEvaluation
	if len(evaluations) > 0 {
		cloned = make(map[string]*gepaCandidateEvaluation, len(evaluations))
		for candidateID, evaluation := range evaluations {
			cloned[candidateID] = cloneGEPACandidateEvaluation(evaluation)
		}
	}

	s.mu.Lock()
	defer s.mu.Unlock()
	s.candidateValidationEvals = cloned
}

// GetCandidateValidationEvaluation returns the cached validation evaluation for
// a candidate from the latest validation pass.
func (s *GEPAState) GetCandidateValidationEvaluation(candidateID string) *gepaCandidateEvaluation {
	if s == nil {
		return nil
	}

	s.mu.RLock()
	defer s.mu.RUnlock()
	return cloneGEPACandidateEvaluation(s.candidateValidationEvals[candidateID])
}

// BestCandidateForApplication returns the final candidate that should be
// surfaced to callers, preferring the best validation candidate when one
// exists and otherwise falling back to the best training candidate.
func (s *GEPAState) BestCandidateForApplication() (*GEPACandidate, float64, bool) {
	if s == nil {
		return nil, 0, false
	}

	s.mu.RLock()
	defer s.mu.RUnlock()

	switch {
	case s.BestValidationCandidate != nil:
		return CloneCandidate(s.BestValidationCandidate), s.BestValidationFitness, true
	case s.BestCandidate != nil:
		return CloneCandidate(s.BestCandidate), s.BestFitness, false
	default:
		return nil, 0, false
	}
}

func (s *GEPAState) ResetEvaluationCaseCache() {
	if s == nil {
		return
	}

	s.mu.Lock()
	defer s.mu.Unlock()
	s.evaluationCaseCache = make(map[string]*gepaEvaluationCase)
}

func (s *GEPAState) GetEvaluationCaseCache(key string) *gepaEvaluationCase {
	if s == nil || strings.TrimSpace(key) == "" {
		return nil
	}

	s.mu.RLock()
	defer s.mu.RUnlock()
	return cloneCachedEvaluationCase(s.evaluationCaseCache[key])
}

func (s *GEPAState) UpsertEvaluationCaseCache(key string, cached *gepaEvaluationCase) {
	if s == nil || strings.TrimSpace(key) == "" || cached == nil {
		return
	}

	s.mu.Lock()
	defer s.mu.Unlock()

	if s.evaluationCaseCache == nil {
		s.evaluationCaseCache = make(map[string]*gepaEvaluationCase)
	}
	s.evaluationCaseCache[key] = cloneCachedEvaluationCase(cached)
}

// SetValidationFrontier replaces the current validation frontier and candidate
// coverage counts derived from the latest validation pass.
func (s *GEPAState) SetValidationFrontier(frontier map[int]*gepaValidationFrontierEntry, coverage map[string]int) {
	if s == nil {
		return
	}

	var clonedFrontier map[int]*gepaValidationFrontierEntry
	if len(frontier) > 0 {
		clonedFrontier = make(map[int]*gepaValidationFrontierEntry, len(frontier))
		for caseIndex, entry := range frontier {
			clonedFrontier[caseIndex] = cloneValidationFrontierEntry(entry)
		}
	}

	var clonedCoverage map[string]int
	if len(coverage) > 0 {
		clonedCoverage = make(map[string]int, len(coverage))
		for candidateID, count := range coverage {
			clonedCoverage[candidateID] = count
		}
	}

	s.mu.Lock()
	defer s.mu.Unlock()
	s.ValidationFrontier = clonedFrontier
	s.ValidationCoverage = clonedCoverage
}

// ValidationFrontierSnapshot returns cloned validation-frontier state for
// selection and tests without exposing shared mutable maps.
func (s *GEPAState) ValidationFrontierSnapshot() (map[int]*gepaValidationFrontierEntry, map[string]int) {
	if s == nil {
		return nil, nil
	}

	s.mu.RLock()
	defer s.mu.RUnlock()

	var frontier map[int]*gepaValidationFrontierEntry
	if len(s.ValidationFrontier) > 0 {
		frontier = make(map[int]*gepaValidationFrontierEntry, len(s.ValidationFrontier))
		for caseIndex, entry := range s.ValidationFrontier {
			frontier[caseIndex] = cloneValidationFrontierEntry(entry)
		}
	}

	var coverage map[string]int
	if len(s.ValidationCoverage) > 0 {
		coverage = make(map[string]int, len(s.ValidationCoverage))
		for candidateID, count := range s.ValidationCoverage {
			coverage[candidateID] = count
		}
	}

	return frontier, coverage
}

func (s *GEPAState) HasRecordedMerge(key string) bool {
	if s == nil || strings.TrimSpace(key) == "" {
		return false
	}

	s.mu.RLock()
	defer s.mu.RUnlock()
	return s.PerformedMerges[key]
}

func (s *GEPAState) MergeBudgetAvailable(maxInvocations int) bool {
	if s == nil {
		return false
	}
	if maxInvocations <= 0 {
		return true
	}

	s.mu.RLock()
	defer s.mu.RUnlock()
	return s.MergeInvocations < maxInvocations
}

func (s *GEPAState) RecordMergeInvocation(key string, maxInvocations int) bool {
	if s == nil || strings.TrimSpace(key) == "" {
		return false
	}

	s.mu.Lock()
	defer s.mu.Unlock()

	if maxInvocations > 0 && s.MergeInvocations >= maxInvocations {
		return false
	}
	if s.PerformedMerges == nil {
		s.PerformedMerges = make(map[string]bool)
	}
	if s.PerformedMerges[key] {
		return false
	}

	s.PerformedMerges[key] = true
	s.MergeInvocations++
	return true
}

func cloneValidationFrontierEntry(entry *gepaValidationFrontierEntry) *gepaValidationFrontierEntry {
	if entry == nil {
		return nil
	}

	return &gepaValidationFrontierEntry{
		CaseIndex:    entry.CaseIndex,
		CandidateID:  entry.CandidateID,
		CandidateIDs: append([]string(nil), entry.CandidateIDs...),
		Score:        entry.Score,
		Example:      cloneEvaluationExample(entry.Example),
	}
}

// UpsertCandidateEvaluation updates the cached evaluation for a single
// candidate without replacing the rest of the current evaluation cache.
func (s *GEPAState) UpsertCandidateEvaluation(candidateID string, evaluation *gepaCandidateEvaluation) {
	if s == nil || strings.TrimSpace(candidateID) == "" {
		return
	}

	s.mu.Lock()
	defer s.mu.Unlock()

	if s.candidateEvaluations == nil {
		s.candidateEvaluations = make(map[string]*gepaCandidateEvaluation)
	}
	s.candidateEvaluations[candidateID] = cloneGEPACandidateEvaluation(evaluation)
}

// GEPA represents the main GEPA optimizer.
type GEPA struct {
	config *GEPAConfig
	state  *GEPAState

	// LLMs
	reflectionLLM core.PromptModel

	// Progress reporting
	progressReporter core.ProgressReporter

	// Random number generator
	rng *rand.Rand

	// stopRun cancels the current compilation with a cause. It is set only
	// while compile runs.
	stopRun atomic.Pointer[context.CancelCauseFunc]
}

// evalPolicy returns the configured policy, or DefaultEvalPolicy for an
// optimizer without a config.
func (g *GEPA) evalPolicy() EvalPolicy {
	if g == nil || g.config == nil {
		return DefaultEvalPolicy()
	}
	return g.config.EvalPolicy
}

// MultiObjectiveFitness stores diagnostic objectives for external evaluators.
// GEPA selection uses per-example metric scores, not this vector.
type MultiObjectiveFitness struct {
	// Core objectives
	SuccessRate    float64 `json:"success_rate"`   // Objective 1: Basic success rate
	OutputQuality  float64 `json:"output_quality"` // Objective 2: Quality of outputs
	Efficiency     float64 `json:"efficiency"`     // Objective 3: Execution efficiency
	Robustness     float64 `json:"robustness"`     // Objective 4: Error handling capability
	Generalization float64 `json:"generalization"` // Objective 5: Cross-context performance

	// Meta-objectives
	Diversity  float64 `json:"diversity"`  // Population diversity contribution
	Innovation float64 `json:"innovation"` // Novel solution characteristics

	// Aggregated score for backward compatibility
	WeightedScore float64 `json:"weighted_score"`
}

// ComputeWeightedScore aggregates the objective vector using the supplied weights.
func (f *MultiObjectiveFitness) ComputeWeightedScore(weights map[string]float64) float64 {
	if weights == nil {
		weights = DefaultMultiObjectiveWeights()
	}

	return f.SuccessRate*weights[objectiveSuccess] +
		f.OutputQuality*weights[objectiveQuality] +
		f.Efficiency*weights[objectiveEfficiency] +
		f.Robustness*weights[objectiveRobustness] +
		f.Generalization*weights[objectiveGeneralization] +
		f.Diversity*weights[objectiveDiversity] +
		f.Innovation*weights[objectiveInnovation]
}

// NewGEPA creates a new GEPA optimizer with the given configuration.
func NewGEPA(config *GEPAConfig) (*GEPA, error) {
	if config == nil {
		config = DefaultGEPAConfig()
	}

	// Merge with defaults for any missing fields
	defaults := DefaultGEPAConfig()
	if config.ConcurrencyLevel <= 0 {
		config.ConcurrencyLevel = defaults.ConcurrencyLevel
	}
	if config.EvaluationBatchSize <= 0 {
		config.EvaluationBatchSize = defaults.EvaluationBatchSize
	}
	if config.ValidationSplit < 0 {
		config.ValidationSplit = defaults.ValidationSplit
	}
	if config.ValidationSplit > 1 {
		config.ValidationSplit = 0.9
	}
	if config.TournamentSize <= 0 {
		config.TournamentSize = defaults.TournamentSize
	}
	if config.MaxMergeInvocations <= 0 {
		config.MaxMergeInvocations = defaults.MaxMergeInvocations
	}
	if config.SelectionStrategy == "" {
		config.SelectionStrategy = defaults.SelectionStrategy
	}
	switch config.ComponentSelection {
	case "", componentSelectionRandom, componentSelectionRoundRobin, componentSelectionAll:
		if config.ComponentSelection == "" {
			config.ComponentSelection = defaults.ComponentSelection
		}
	default:
		config.ComponentSelection = defaults.ComponentSelection
	}

	// Initialize LLMs
	generationLLM := config.GenerationLLM
	if generationLLM == nil {
		generationLLM = core.GetDefaultLLM()
	}

	reflectionLLM := config.ReflectionLLM
	if reflectionLLM == nil {
		reflectionLLM = core.GetTeacherLLM()
	}
	if reflectionLLM == nil {
		reflectionLLM = generationLLM
	}
	if reflectionLLM == nil {
		return nil, fmt.Errorf("no LLM available for GEPA reflection")
	}
	// Initialize random number generator
	seed := config.RandomSeed
	if seed == 0 {
		seed = time.Now().UnixNano()
	}
	rng := rand.New(rand.NewSource(seed))

	return &GEPA{
		config:        config,
		state:         NewGEPAState(),
		reflectionLLM: reflectionLLM,
		rng:           rng,
	}, nil
}

// SetProgressReporter sets a progress reporter for the optimizer.
func (g *GEPA) SetProgressReporter(reporter core.ProgressReporter) {
	g.progressReporter = reporter
}

// GetOptimizationState returns the current optimization state.
func (g *GEPA) GetOptimizationState() *GEPAState {
	return g.state
}

// Compile optimizes the program's nested Predict instructions. For named
// texts outside a program, use SearchTexts. Compile serializes metric and
// FeedbackEvaluator calls.
func (g *GEPA) Compile(ctx context.Context, program core.Program, dataset core.Dataset, metric core.Metric) (core.Program, error) {
	return g.compile(ctx, program, dataset, core.MetricScorer(metric), false)
}

// CompileWithScorer optimizes a program from materialized, read-only examples. It
// calls scorer and FeedbackEvaluator from up to ConcurrencyLevel goroutines at
// once, so both must be safe for concurrent use. An example the scorer cannot
// score counts as zero and is scored again the next time its candidate is
// evaluated.
func (g *GEPA) CompileWithScorer(ctx context.Context, program core.Program, examples []core.Example, scorer core.Scorer) (core.Program, error) {
	return g.compile(ctx, program, newGEPAExampleDataset(examples), scorer, true)
}

func (g *GEPA) compile(ctx context.Context, program core.Program, dataset core.Dataset, scorer core.Scorer, concurrentScoring bool) (core.Program, error) {
	optimizedProgram, err := cloneForOptimization(program, predictorLeaves)
	if err != nil {
		return program, err
	}
	if scorer == nil {
		return program, fmt.Errorf("optimizers: metric is required")
	}
	if err := g.startRun(); err != nil {
		return program, err
	}
	trainDataset, validation, err := g.prepareOptimizationDatasets(dataset)
	if err != nil {
		return program, err
	}
	if trainDataset == nil {
		return program, fmt.Errorf("optimizers: training dataset is required")
	}
	train, err := core.MaterializeDatasetContext(ctx, trainDataset)
	if err != nil {
		return program, err
	}
	g.installInterceptors(optimizedProgram)
	adapter := newGEPAScorerAdapter(optimizedProgram, slices.Concat(train, validation), scorer, concurrentScoring)
	if err := g.search(ctx, componentTextsFromProgram(optimizedProgram), adapter, len(train)); err != nil {
		return program, err
	}
	// Keep the caller's interceptors, not the temporary GEPA trackers.
	return g.applyBestCandidate(program), nil
}

func (g *GEPA) startRun() error {
	if g.config.MaxGenerations <= 0 && g.config.MaxMetricCalls <= 0 {
		return fmt.Errorf("optimizers: a metric budget or iteration limit is required")
	}
	resumed, err := g.prepareRunState()
	if err != nil {
		return err
	}
	if !resumed {
		g.state = NewGEPAState()
		if g.config.RandomSeed != 0 {
			g.rng = rand.New(rand.NewSource(g.config.RandomSeed))
		}
	}
	g.state.ResetEvaluationCaseCache()
	return nil
}

func (g *GEPA) search(ctx context.Context, seed map[string]string, adapter *gepaEvaluationAdapter, trainCount int) error {
	ctx, _ = core.StartSpan(ctx, "GEPA.Compile")
	defer core.EndSpan(ctx)

	logger := logging.GetLogger()
	logger.Info(ctx, "Starting GEPA optimization with max_metric_calls=%d, max_generations=%d",
		g.config.MaxMetricCalls,
		g.config.MaxGenerations)
	ctx = g.withGEPAState(ctx)

	// A candidate evaluation that exceeds EvalPolicy.MaxErrors stops the run by
	// cancelling ctx with that error as the cause.
	ctx, stopRun := context.WithCancelCause(ctx)
	defer stopRun(nil)
	g.stopRun.Store(&stopRun)
	defer g.stopRun.Store(nil)

	train := adapter.withBatch(adapter.batch[:trainCount])
	err := g.runIterativeOptimizationLoop(ctx, seed, train, adapter.batch[trainCount:])
	var maxErrors *maxErrorsError
	if errors.As(context.Cause(ctx), &maxErrors) {
		return maxErrors
	}
	if err != nil {
		return err
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	g.logOptimizationResults(ctx)
	return nil
}

func (g *GEPA) runIterativeOptimizationLoop(ctx context.Context, seed map[string]string, train *gepaEvaluationAdapter, validation []gepaInput) error {
	if len(train.batch) == 0 {
		return fmt.Errorf("optimizers: training dataset must not be empty")
	}
	// A rotating minibatch is not a comparable all-time score. Without a
	// holdout, use the complete training set for validation/final selection.
	if len(validation) == 0 {
		validation = train.batch
	}
	if g.getCurrentPopulation() == nil {
		g.resetValidationState()
		if err := g.initializePopulation(ctx, seed); err != nil {
			return fmt.Errorf("failed to initialize population: %w", err)
		}
		g.state.CurrentGeneration = 0
	}

	validationAdapter := train.withBatch(validation)
	// Fresh runs validate only the seed. Checkpoints omit transient evaluations,
	// so resumed runs rehydrate each retained candidate once, charging the budget.
	for _, candidate := range g.getCurrentPopulation().Candidates {
		if !g.validateRetainedCandidate(ctx, candidate, validationAdapter) {
			return g.saveRunState()
		}
	}
	if err := g.saveRunState(); err != nil {
		return err
	}

	for generation := g.state.CurrentGeneration + 1; g.config.MaxGenerations <= 0 || generation < g.config.MaxGenerations; generation++ {
		if err := ctx.Err(); err != nil {
			return err
		}
		if decision := g.evaluateStopDecision(ctx); decision != nil {
			g.recordStopDecision(decision)
			return g.saveRunState()
		}
		if g.validationIsPerfect() {
			g.recordStopDecision(&GEPAStopDecision{Reason: "perfect_validation"})
			return g.saveRunState()
		}
		adapter := train.withBatch(g.evaluationBatchForGeneration(train.batch, generation-1))
		g.state.CurrentGeneration = generation
		if !g.runCandidateIteration(ctx, adapter, validationAdapter) {
			return g.saveRunState()
		}
		if err := g.saveRunState(); err != nil {
			return err
		}
		if g.config.MaxMetricCalls > 0 {
			g.reportOptimizationProgress("GEPA Metric Calls", g.state.MetricCallCount(), g.config.MaxMetricCalls)
		} else {
			g.reportOptimizationProgress("GEPA Iterations", generation+1, g.config.MaxGenerations)
		}
	}
	g.recordStopDecision(&GEPAStopDecision{Reason: "iteration_limit"})
	return g.saveRunState()
}

func (g *GEPA) prepareOptimizationDatasets(dataset core.Dataset) (core.Dataset, []core.Example, error) {
	if dataset == nil {
		return dataset, nil, nil
	}
	if len(g.config.ValidationExamples) > 0 {
		trainExamples := core.DatasetToSlice(dataset)
		if len(trainExamples) == 0 {
			return nil, nil, fmt.Errorf("optimizers: explicit validation examples require at least one training example")
		}
		return newGEPAExampleDataset(cloneEvaluationExamples(trainExamples)), cloneEvaluationExamples(g.config.ValidationExamples), nil
	}
	if g.config.ValidationSplit <= 0 {
		return dataset, nil, nil
	}

	allExamples := core.DatasetToSlice(dataset)
	if len(allExamples) <= 1 {
		return newGEPAExampleDataset(allExamples), nil, nil
	}

	allExamples = cloneEvaluationExamples(allExamples)
	rng := g.rng
	if rng == nil {
		rng = rand.New(rand.NewSource(0))
	}
	// Validation uses a shuffled holdout slice so ordered datasets do not bias the
	// tail examples into becoming the validation set by construction.
	rng.Shuffle(len(allExamples), func(i, j int) {
		allExamples[i], allExamples[j] = allExamples[j], allExamples[i]
	})

	validationCount := int(math.Ceil(float64(len(allExamples)) * g.config.ValidationSplit))
	if validationCount >= len(allExamples) {
		validationCount = len(allExamples) - 1
	}
	if validationCount <= 0 {
		return newGEPAExampleDataset(allExamples), nil, nil
	}

	split := len(allExamples) - validationCount
	trainExamples := allExamples[:split]
	validationExamples := allExamples[split:]
	if len(trainExamples) == 0 {
		return nil, nil, fmt.Errorf("optimizers: validation split consumed all training examples")
	}

	return newGEPAExampleDataset(trainExamples), validationExamples, nil
}

func (g *GEPA) resetValidationState() {
	if g == nil || g.state == nil {
		return
	}

	g.state.mu.Lock()
	defer g.state.mu.Unlock()
	g.state.candidateValidationEvals = make(map[string]*gepaCandidateEvaluation)
	g.state.ValidationFrontier = make(map[int]*gepaValidationFrontierEntry)
	g.state.ValidationCoverage = make(map[string]int)
	g.state.BestValidationCandidate = nil
	g.state.BestValidationFitness = math.Inf(-1)
	g.state.LastValidatedGeneration = -1
}

func (g *GEPA) setBestValidationCandidate(candidate *GEPACandidate, fitness float64) {
	if g == nil || g.state == nil || candidate == nil || math.IsInf(fitness, -1) {
		return
	}

	g.state.mu.Lock()
	defer g.state.mu.Unlock()

	if g.state.BestValidationCandidate == nil || fitness > g.state.BestValidationFitness ||
		(fitness == g.state.BestValidationFitness && candidate.ID < g.state.BestValidationCandidate.ID) {
		g.state.BestValidationCandidate = CloneCandidate(candidate)
		g.state.BestValidationFitness = fitness
	}
}

func buildValidationFrontier(evaluations map[string]*gepaCandidateEvaluation) (map[int]*gepaValidationFrontierEntry, map[string]int) {
	if len(evaluations) == 0 {
		return nil, nil
	}

	frontier := make(map[int]*gepaValidationFrontierEntry)
	candidateIDs := make([]string, 0, len(evaluations))
	candidateScores := make(map[string]float64, len(evaluations))
	for candidateID := range evaluations {
		candidateIDs = append(candidateIDs, candidateID)
	}
	sort.Strings(candidateIDs)

	for _, candidateID := range candidateIDs {
		evaluation := evaluations[candidateID]
		if evaluation == nil {
			continue
		}
		candidateScores[candidateID] = evaluation.AverageScore

		for caseIndex, evalCase := range evaluation.Cases {
			score := evalCase.Score
			if evalCase.Err != nil || math.IsNaN(score) || math.IsInf(score, 0) {
				continue
			}
			current := frontier[caseIndex]
			switch {
			case current == nil || score > current.Score:
				frontier[caseIndex] = &gepaValidationFrontierEntry{
					CaseIndex:    caseIndex,
					CandidateID:  candidateID,
					CandidateIDs: []string{candidateID},
					Score:        score,
					Example:      cloneEvaluationExample(evalCase.Example),
				}
			case score == current.Score:
				current.CandidateIDs = append(current.CandidateIDs, candidateID)
				if current.CandidateID == "" || candidateID < current.CandidateID {
					current.CandidateID = candidateID
				}
			}
		}
	}

	prunedFrontier := pruneValidationFrontier(frontier, candidateScores)
	coverage := make(map[string]int)
	for _, entry := range prunedFrontier {
		if entry == nil {
			continue
		}
		for _, candidateID := range entry.CandidateIDs {
			coverage[candidateID]++
		}
	}

	return prunedFrontier, coverage
}

func pruneValidationFrontier(frontier map[int]*gepaValidationFrontierEntry, candidateScores map[string]float64) map[int]*gepaValidationFrontierEntry {
	if len(frontier) == 0 {
		return nil
	}

	orderedCandidateIDs := validationFrontierCandidateIDs(frontier)
	if len(orderedCandidateIDs) <= 1 {
		return frontier
	}

	sort.SliceStable(orderedCandidateIDs, func(i, j int) bool {
		left := orderedCandidateIDs[i]
		right := orderedCandidateIDs[j]
		leftScore := candidateScores[left]
		rightScore := candidateScores[right]
		if leftScore == rightScore {
			return left < right
		}
		return leftScore < rightScore
	})

	remaining := make(map[string]struct{}, len(orderedCandidateIDs))
	for _, candidateID := range orderedCandidateIDs {
		remaining[candidateID] = struct{}{}
	}

	for _, candidateID := range orderedCandidateIDs {
		if _, ok := remaining[candidateID]; !ok {
			continue
		}
		if isValidationFrontierCandidateDominated(candidateID, remaining, frontier) {
			delete(remaining, candidateID)
		}
	}

	prunedFrontier := make(map[int]*gepaValidationFrontierEntry, len(frontier))
	for caseIndex, entry := range frontier {
		if entry == nil {
			continue
		}

		candidateIDs := make([]string, 0, len(entry.CandidateIDs))
		for _, candidateID := range entry.CandidateIDs {
			if _, ok := remaining[candidateID]; ok {
				candidateIDs = append(candidateIDs, candidateID)
			}
		}
		if len(candidateIDs) == 0 {
			continue
		}

		prunedFrontier[caseIndex] = &gepaValidationFrontierEntry{
			CaseIndex:    entry.CaseIndex,
			CandidateID:  candidateIDs[0],
			CandidateIDs: candidateIDs,
			Score:        entry.Score,
			Example:      cloneEvaluationExample(entry.Example),
		}
	}

	return prunedFrontier
}

func validationFrontierCandidateIDs(frontier map[int]*gepaValidationFrontierEntry) []string {
	seen := make(map[string]struct{})
	candidateIDs := make([]string, 0)
	for _, entry := range frontier {
		if entry == nil {
			continue
		}
		for _, candidateID := range entry.CandidateIDs {
			if candidateID == "" {
				continue
			}
			if _, ok := seen[candidateID]; ok {
				continue
			}
			seen[candidateID] = struct{}{}
			candidateIDs = append(candidateIDs, candidateID)
		}
	}
	return candidateIDs
}

func isValidationFrontierCandidateDominated(candidateID string, remaining map[string]struct{}, frontier map[int]*gepaValidationFrontierEntry) bool {
	if candidateID == "" || len(remaining) <= 1 {
		return false
	}

	for _, entry := range frontier {
		if entry == nil || !validationFrontierEntryContainsCandidate(entry, candidateID) {
			continue
		}

		coveredByOther := false
		for _, otherCandidateID := range entry.CandidateIDs {
			if otherCandidateID == candidateID {
				continue
			}
			if _, ok := remaining[otherCandidateID]; ok {
				coveredByOther = true
				break
			}
		}
		if !coveredByOther {
			return false
		}
	}

	return true
}

func validationFrontierEntryContainsCandidate(entry *gepaValidationFrontierEntry, candidateID string) bool {
	if entry == nil || candidateID == "" {
		return false
	}
	for _, currentCandidateID := range entry.CandidateIDs {
		if currentCandidateID == candidateID {
			return true
		}
	}
	return false
}

func (g *GEPA) reportOptimizationProgress(phase string, current, total int) {
	if g.progressReporter == nil {
		return
	}
	g.progressReporter.Report(phase, current, total)
}

// withGEPAState adds GEPA state to the context.
func (g *GEPA) withGEPAState(ctx context.Context) context.Context {
	return context.WithValue(ctx, gepaStateKey, g.state)
}

// GetGEPAState retrieves GEPA state from context.
func GetGEPAState(ctx context.Context) *GEPAState {
	if state, ok := ctx.Value(gepaStateKey).(*GEPAState); ok {
		return state
	}
	return nil
}

// installInterceptors applies GEPA interceptors to the program.
func (g *GEPA) installInterceptors(program core.Program) {
	for _, target := range instructionTargets(program) {
		module := target.Predict
		// Distinguish siblings with the same display name in GEPA's traces
		// without changing the identity seen by the caller's interceptors.
		name := target.name
		observer := func(ctx context.Context, inputs map[string]any, _ *core.ModuleInfo, next core.ModuleHandler, opts ...core.Option) (map[string]any, error) {
			state := GetGEPAState(ctx)
			if state == nil {
				return next(ctx, inputs, opts...)
			}
			// ReAct reuses its state map across steps.
			in := maps.Clone(inputs)
			start := time.Now()
			outputs, err := next(ctx, inputs, opts...)
			state.AddTraceContext(ctx, &ExecutionTrace{
				CandidateID: CurrentCandidateID(ctx), ModuleName: name,
				Inputs: in, Outputs: maps.Clone(outputs), Error: err, Success: err == nil,
				Timestamp: start, Duration: time.Since(start),
			})
			return outputs, err
		}
		module.SetInterceptors(append([]core.ModuleInterceptor{observer}, module.GetInterceptors()...))
	}
}

// CurrentCandidateID returns the GEPA candidate ID attached to the context, or
// "unknown" when the context is outside an active GEPA evaluation.
func CurrentCandidateID(ctx context.Context) string {
	if candidateID, ok := ctx.Value(candidateIDKey).(string); ok {
		return candidateID
	}
	return "unknown"
}

// logOptimizationResults logs the final optimization results.
func (g *GEPA) logOptimizationResults(ctx context.Context) {
	logger := logging.GetLogger()

	duration := time.Since(g.state.StartTime)

	logger.Info(ctx, "GEPA optimization completed: duration=%v, generations=%d, best_fitness=%.3f",
		duration,
		g.state.CurrentGeneration,
		g.state.BestFitness)
	logger.Info(ctx, "GEPA run control summary: metric_calls=%d, stop_reason=%s",
		g.state.MetricCalls,
		g.state.StopReason)

	if g.state.BestCandidate != nil {
		logger.Info(ctx, "Best candidate found: id=%s, generation=%d, fitness=%.3f, instruction=%s",
			g.state.BestCandidate.ID,
			g.state.BestCandidate.Generation,
			g.state.BestCandidate.Fitness,
			g.state.BestCandidate.Instruction)
	}
	if g.state.BestValidationCandidate != nil {
		logger.Info(ctx, "Best validation candidate found: id=%s, generation=%d, validation_fitness=%.3f, instruction=%s",
			g.state.BestValidationCandidate.ID,
			g.state.BestValidationCandidate.Generation,
			g.state.BestValidationFitness,
			g.state.BestValidationCandidate.Instruction)
	}
}

// Population Management Methods

// initializePopulation creates the initial population of prompt candidates.
func (g *GEPA) initializePopulation(ctx context.Context, baseComponentTexts map[string]string) error {
	moduleNames := componentModuleNames(baseComponentTexts)
	if len(moduleNames) == 0 {
		return fmt.Errorf("optimizers: seed program must contain at least one module")
	}
	moduleName := moduleNames[0]
	seed := &GEPACandidate{
		ID: g.generateCandidateID(), ModuleName: moduleName,
		Instruction: baseComponentTexts[moduleName], ComponentTexts: baseComponentTexts,
		CreatedAt: time.Now(),
	}
	population := &Population{
		Candidates: []*GEPACandidate{seed},
	}
	g.state.mu.Lock()
	g.state.PopulationHistory = []*Population{population}
	g.state.mu.Unlock()
	logging.GetLogger().Info(ctx, "Initialized GEPA with the seed program (%d modules)", len(moduleNames))
	return nil
}

// generateCandidateID generates a unique ID for candidates.
func (g *GEPA) generateCandidateID() string {
	return fmt.Sprintf("gepa_%d_%d", time.Now().UnixNano(), g.rng.Intn(10000))
}

// getCurrentPopulation returns the current population.
func (g *GEPA) getCurrentPopulation() *Population {
	g.state.mu.RLock()
	defer g.state.mu.RUnlock()

	if len(g.state.PopulationHistory) > 0 {
		return g.state.PopulationHistory[len(g.state.PopulationHistory)-1]
	}

	return nil
}

// updateBestCandidate updates the best candidate if a better one is found.
func (g *GEPA) updateBestCandidate(candidate *GEPACandidate) {
	g.state.mu.Lock()
	defer g.state.mu.Unlock()

	if g.state.BestCandidate == nil || candidate.Fitness > g.state.BestFitness {
		g.state.BestCandidate = candidate
		g.state.BestFitness = candidate.Fitness
		g.state.LastImprovement = time.Now()

		logger := logging.GetLogger()
		logger.Info(context.Background(), "New best candidate found: id=%s, fitness=%.3f, generation=%d, instruction=%s",
			candidate.ID,
			candidate.Fitness,
			candidate.Generation,
			candidate.Instruction)
	}
}

func (g *GEPA) prepareCandidateForComponentUpdate(source *GEPACandidate, moduleName string) *GEPACandidate {
	if source == nil {
		return nil
	}

	focused := g.copyCandidate(source)
	focused.ModuleName = moduleName
	focused.Instruction = candidateInstructionForModule(source, moduleName)
	return focused
}

type gepaComponentSelectionPlan struct {
	modules    []string
	nextCursor int
}

func (g *GEPA) selectComponentsForUpdate(candidate *GEPACandidate) gepaComponentSelectionPlan {
	if candidate == nil {
		return gepaComponentSelectionPlan{}
	}

	moduleNames := componentModuleNames(cloneCandidateComponentTexts(candidate))
	if len(moduleNames) == 0 {
		return gepaComponentSelectionPlan{}
	}

	switch g.config.ComponentSelection {
	case componentSelectionAll:
		return gepaComponentSelectionPlan{
			modules:    moduleNames,
			nextCursor: componentSelectionCursor(candidate),
		}
	case componentSelectionRandom:
		return gepaComponentSelectionPlan{
			modules:    []string{moduleNames[g.rng.Intn(len(moduleNames))]},
			nextCursor: componentSelectionCursor(candidate),
		}
	default:
		cursor := componentSelectionCursor(candidate)
		index := cursor % len(moduleNames)
		return gepaComponentSelectionPlan{
			modules:    []string{moduleNames[index]},
			nextCursor: (index + 1) % len(moduleNames),
		}
	}
}

func componentSelectionCursor(candidate *GEPACandidate) int {
	if candidate == nil || candidate.Metadata == nil {
		return 0
	}

	switch value := candidate.Metadata[gepaComponentSelectionCursorMetadataKey].(type) {
	case int:
		if value >= 0 {
			return value
		}
	case float64:
		if value >= 0 {
			return int(value)
		}
	}

	return 0
}

func (g *GEPA) applyComponentSelectionState(candidate *GEPACandidate, nextCursor int) *GEPACandidate {
	if candidate == nil {
		return nil
	}
	if candidate.Metadata == nil {
		candidate.Metadata = make(map[string]any)
	}
	candidate.Metadata[gepaComponentSelectionCursorMetadataKey] = nextCursor
	return candidate
}

// selectCandidates returns candidates sampled according to the configured
// selection strategy.
func (g *GEPA) selectCandidates(population *Population, count int) []*GEPACandidate {
	if population == nil || len(population.Candidates) == 0 {
		return nil
	}
	if count <= 0 {
		count = 1
	}

	// Never mix training and holdout scores. A partially validated population
	// falls back to the stable training batch until the next validation pass.
	selectionPopulation, hasCoverage := g.metricSelectionPopulation(population, true)
	if !hasCoverage {
		selectionPopulation = population
	} else if g.config.SelectionStrategy != "pareto" && g.config.SelectionStrategy != "adaptive_pareto" {
		// Coverage is a Pareto sampling weight, not a scalar fitness. In
		// particular, pruning tied winners must not penalize equally accurate
		// candidates in tournament or metric-weighted roulette selection.
		for _, candidate := range selectionPopulation.Candidates {
			candidate.Fitness = g.state.GetCandidateValidationEvaluation(candidate.ID).AverageScore
		}
		g.recomputePopulationBest(selectionPopulation)
	}

	var selected []*GEPACandidate
	switch g.config.SelectionStrategy {
	case "roulette":
		selected = g.rouletteSelection(selectionPopulation, count)
	case "pareto", "adaptive_pareto":
		// Both names use the paper's per-example frontier, sampled in proportion
		// to coverage after pruning redundant tied winners. No heuristic fallback.
		if !hasCoverage {
			selectionPopulation, hasCoverage = g.metricSelectionPopulation(population, false)
		}
		if hasCoverage {
			selected = g.rouletteSelection(selectionPopulation, count)
		} else {
			selected = g.tournamentSelection(population, count)
		}
	default:
		selected = g.tournamentSelection(selectionPopulation, count)
	}

	// Coverage lives only on selection copies; candidate fitness remains the
	// user's average metric for acceptance, convergence, and final selection.
	for i, candidate := range selected {
		selected[i] = g.findPopulationCandidateByID(population, candidate.ID)
	}
	return selected
}

func (g *GEPA) selectCandidateForUpdate(population *Population) *GEPACandidate {
	selected := g.selectCandidates(population, 1)
	if len(selected) > 0 && selected[0] != nil {
		return selected[0]
	}
	if population == nil || len(population.Candidates) == 0 {
		return nil
	}
	return population.Candidates[g.rng.Intn(len(population.Candidates))]
}

// metricSelectionPopulation derives coverage from a complete, aligned batch of
// metric evaluations. It is shared by training and validation selection.
func (g *GEPA) metricSelectionPopulation(population *Population, validation bool) (*Population, bool) {
	if population == nil || len(population.Candidates) == 0 || g.state == nil {
		return nil, false
	}
	evaluations := make(map[string]*gepaCandidateEvaluation, len(population.Candidates))
	var batchKeys []string
	for _, candidate := range population.Candidates {
		if candidate == nil {
			continue
		}
		var evaluation *gepaCandidateEvaluation
		if validation {
			evaluation = g.state.GetCandidateValidationEvaluation(candidate.ID)
		} else {
			evaluation = g.state.GetCandidateEvaluation(candidate.ID)
		}
		if evaluation == nil || len(evaluation.Cases) == 0 {
			return nil, false
		}
		keys := make([]string, len(evaluation.Cases))
		for i, evalCase := range evaluation.Cases {
			keys[i] = evalCase.key
		}
		if batchKeys == nil {
			batchKeys = keys
		} else if !slices.Equal(batchKeys, keys) {
			return nil, false
		}
		evaluations[candidate.ID] = evaluation
	}

	frontier, coverage := buildValidationFrontier(evaluations)
	if len(coverage) == 0 {
		return nil, false
	}
	selectionPopulation := &Population{Generation: population.Generation}
	for _, candidate := range population.Candidates {
		if candidate == nil {
			continue
		}
		cloned := g.copyCandidate(candidate)
		cloned.Fitness = float64(coverage[candidate.ID]) / float64(len(frontier))
		selectionPopulation.Candidates = append(selectionPopulation.Candidates, cloned)
	}
	g.recomputePopulationBest(selectionPopulation)
	return selectionPopulation, true
}

func (g *GEPA) findPopulationCandidateByID(population *Population, candidateID string) *GEPACandidate {
	if population == nil || strings.TrimSpace(candidateID) == "" {
		return nil
	}

	for _, candidate := range population.Candidates {
		if candidate != nil && candidate.ID == candidateID {
			return candidate
		}
	}

	return nil
}

func (g *GEPA) recomputePopulationBest(population *Population) {
	if population == nil {
		return
	}

	population.BestCandidate = nil
	population.BestFitness = math.Inf(-1)
	for _, candidate := range population.Candidates {
		if candidate == nil {
			continue
		}
		if population.BestCandidate == nil || candidate.Fitness > population.BestFitness {
			population.BestCandidate = candidate
			population.BestFitness = candidate.Fitness
		}
	}
	if population.BestCandidate == nil {
		population.BestFitness = 0.0
	}
}

// tournamentSelection implements tournament selection.
func (g *GEPA) tournamentSelection(population *Population, count int) []*GEPACandidate {
	selected := make([]*GEPACandidate, 0, count)

	for i := 0; i < count; i++ {
		// Run tournament
		tournament := make([]*GEPACandidate, g.config.TournamentSize)
		for j := 0; j < g.config.TournamentSize; j++ {
			idx := g.rng.Intn(len(population.Candidates))
			tournament[j] = population.Candidates[idx]
		}

		// Select best from tournament
		best := tournament[0]
		for _, candidate := range tournament[1:] {
			if candidate.Fitness > best.Fitness {
				best = candidate
			}
		}

		selected = append(selected, best)
	}

	return selected
}

// rouletteSelection implements roulette wheel selection.
func (g *GEPA) rouletteSelection(population *Population, count int) []*GEPACandidate {
	// Calculate fitness sum
	totalFitness := 0.0
	for _, candidate := range population.Candidates {
		totalFitness += candidate.Fitness
	}

	if totalFitness == 0 {
		// Fallback to random selection if no fitness
		selected := make([]*GEPACandidate, 0, count)
		for i := 0; i < count; i++ {
			idx := g.rng.Intn(len(population.Candidates))
			selected = append(selected, population.Candidates[idx])
		}
		return selected
	}

	selected := make([]*GEPACandidate, 0, count)
	for i := 0; i < count; i++ {
		spin := g.rng.Float64() * totalFitness
		cumulative := 0.0

		for _, candidate := range population.Candidates {
			cumulative += candidate.Fitness
			if cumulative > spin {
				selected = append(selected, candidate)
				break
			}
		}
	}

	return selected
}

// copyCandidate creates a deep copy of a candidate.
func (g *GEPA) copyCandidate(original *GEPACandidate) *GEPACandidate {
	metadata := cloneCandidateMetadata(original.Metadata)

	parentIDs := make([]string, len(original.ParentIDs))
	copy(parentIDs, original.ParentIDs)

	demonstrations := make([]core.Example, len(original.Demonstrations))
	copy(demonstrations, original.Demonstrations)

	return &GEPACandidate{
		ID:             original.ID,
		ModuleName:     original.ModuleName,
		Instruction:    original.Instruction,
		ComponentTexts: cloneComponentTexts(original.ComponentTexts),
		Demonstrations: demonstrations,
		Generation:     original.Generation,
		Fitness:        original.Fitness,
		ParentIDs:      parentIDs,
		CreatedAt:      original.CreatedAt,
		Metadata:       metadata,
	}
}

func applyComponentTexts(program core.Program, componentTexts map[string]string) core.Program {
	modified := program.Clone()
	if len(componentTexts) == 0 {
		return modified
	}

	for _, target := range instructionTargets(modified) {
		if instruction, ok := componentTexts[target.name]; ok {
			target.SetSignature(target.GetSignature().WithInstruction(instruction))
		}
	}

	return modified
}

func extractRichTraceEvidence(trace ExecutionTrace) []string {
	if trace.ContextData == nil {
		return nil
	}

	if raw, ok := trace.ContextData["rich_trace_evidence"]; ok {
		if evidence := utils.DedupeStrings(evidenceFromValue(raw), 0); len(evidence) > 0 {
			return evidence
		}
	}

	evidence := make([]string, 0, 8)
	if termination, ok := trace.ContextData["termination_cause"].(string); ok && strings.TrimSpace(termination) != "" {
		evidence = append(evidence, "termination="+termination)
	}
	if status, ok := trace.ContextData["trace_status"].(string); ok && strings.TrimSpace(status) != "" {
		evidence = append(evidence, "trace_status="+status)
	}
	if failedTests, ok := trace.ContextData["failed_tests"]; ok {
		for _, item := range evidenceFromValue(failedTests) {
			evidence = append(evidence, "failed_test="+item)
		}
	}
	if diagnostics, ok := trace.ContextData["diagnostics"].(map[string]any); ok {
		for _, key := range []string{"evaluation_error", "execution_error", "comparison_error"} {
			if raw, exists := diagnostics[key]; exists {
				if message, ok := raw.(string); ok && strings.TrimSpace(message) != "" {
					evidence = append(evidence, fmt.Sprintf("%s=%s", key, truncateEvidence(message, 100)))
				}
			}
		}
	}
	if len(evidence) == 0 {
		if summary, ok := trace.ContextData["rich_trace_summary"].(string); ok && strings.TrimSpace(summary) != "" {
			evidence = append(evidence, truncateEvidence(summary, 160))
		}
	}

	return utils.DedupeStrings(evidence, 0)
}

func evidenceFromValue(raw any) []string {
	switch value := raw.(type) {
	case []string:
		return append([]string(nil), value...)
	case []any:
		result := make([]string, 0, len(value))
		for _, item := range value {
			if str, ok := item.(string); ok && strings.TrimSpace(str) != "" {
				result = append(result, str)
			}
		}
		return result
	default:
		return nil
	}
}

func truncateEvidence(value string, limit int) string {
	if limit <= 0 || len(value) <= limit {
		return value
	}
	if limit <= 3 {
		return value[:limit]
	}
	return value[:limit-3] + "..."
}

// Convergence and Final Application Methods

// hasConverged checks if the optimization has converged.
func (g *GEPA) hasConverged() bool {
	g.state.mu.Lock()
	defer g.state.mu.Unlock()

	if g.config.StagnationLimit <= 0 {
		return false
	}
	if g.state.ConvergenceStatus.IsConverged {
		return true
	}

	if g.state.ConvergenceStatus.StagnationCount >= g.config.StagnationLimit {
		g.state.ConvergenceStatus.IsConverged = true
		return true
	}

	return false
}

// applyBestCandidate applies the best whole-program candidate to the final
// program. This intentionally prefers a coherent candidate state over the older
// "best module from anywhere in history" composition, matching whole-program
// GEPA semantics even when that means a module-specific local winner from a
// different candidate is not stitched into the final result.
func (g *GEPA) applyBestCandidate(program core.Program) core.Program {
	bestCandidate, bestFitness, usingValidation := g.bestCandidateForApplication()
	if bestCandidate == nil {
		logging.GetLogger().Warn(context.Background(), "No best candidate found, returning original program")
		return program
	}

	logger := logging.GetLogger()
	if usingValidation {
		logger.Info(context.Background(), "Applying best validation candidate to program: id=%s, validation_fitness=%.3f, training_fitness=%.3f, instruction=%s",
			bestCandidate.ID,
			bestFitness,
			bestCandidate.Fitness,
			bestCandidate.Instruction)
	} else {
		logger.Info(context.Background(), "Applying best candidate to program: id=%s, fitness=%.3f, instruction=%s",
			bestCandidate.ID,
			bestCandidate.Fitness,
			bestCandidate.Instruction)
	}

	return applyComponentTexts(program, cloneCandidateComponentTexts(bestCandidate))
}

func (g *GEPA) bestCandidateForApplication() (*GEPACandidate, float64, bool) {
	if g == nil {
		return nil, 0, false
	}

	return g.state.BestCandidateForApplication()
}

// findCandidateInHistory finds a candidate by ID in population history.
func (g *GEPA) findCandidateInHistory(candidateID string) *GEPACandidate {
	for _, population := range g.state.PopulationHistory {
		for _, candidate := range population.Candidates {
			if candidate.ID == candidateID {
				return candidate
			}
		}
	}
	return nil
}
