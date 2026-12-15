// Package modules provides the Parallel execution wrapper for DSPy-Go.
//
// The Parallel module enables concurrent execution of any DSPy module across
// multiple inputs, providing significant performance improvements for batch processing.
//
// Example usage:
//
//	predict := modules.NewPredict(signature)
//	parallel := modules.NewParallel(predict,
//		modules.WithMaxWorkers(4),
//		modules.WithReturnFailures(true))
//
//	batchInputs := []map[string]any{
//		{"input": "first example"},
//		{"input": "second example"},
//		{"input": "third example"},
//	}
//
//	result, err := parallel.Process(ctx, map[string]any{
//		"batch_inputs": batchInputs,
//	})
//
//	results := result["results"].([]map[string]any)
//
// The parallel module automatically manages worker pools, error handling,
// and result collection while maintaining the order of inputs in outputs.
package modules

import (
	"context"
	"fmt"
	"sync"

	"github.com/XiaoConstantine/dspy-go/pkg/core"
	"github.com/XiaoConstantine/dspy-go/pkg/errors"
	"github.com/XiaoConstantine/dspy-go/pkg/internal/predtrace"
	"github.com/XiaoConstantine/dspy-go/pkg/logging"
)

// ParallelOptions configures parallel execution behavior.
type ParallelOptions struct {
	// MaxWorkers sets the maximum number of concurrent workers.
	// If 0, defaults to 100 workers (optimized for I/O-bound remote API calls).
	// For local models (CPU-bound), set to runtime.NumCPU() for optimal performance.
	MaxWorkers int
	// ReturnFailures determines if failed results should be included in output
	ReturnFailures bool
	// StopOnFirstError stops execution on first error encountered
	StopOnFirstError bool
}

// ParallelResult contains the result of a parallel execution.
type ParallelResult struct {
	Index   int            // Original index in the input batch
	Success bool           // Whether execution succeeded
	Output  map[string]any // The actual output
	Error   error          // Error if execution failed
}

// Parallel executes a module against multiple inputs concurrently.
type Parallel struct {
	core.BaseModule
	innerModule core.Module
	options     ParallelOptions
}

// Ensure Parallel implements core.Module.
var _ core.Module = (*Parallel)(nil)

// NewParallel creates a new parallel execution wrapper around a module.
func NewParallel(module core.Module, opts ...ParallelOption) *Parallel {
	// Default options - MaxWorkers=0 means auto-detect from LLM provider
	options := ParallelOptions{
		MaxWorkers:       0, // Auto-detect based on LLM workload type
		ReturnFailures:   false,
		StopOnFirstError: false,
	}

	// Apply custom options
	for _, opt := range opts {
		opt(&options)
	}

	// Copy the signature from the inner module
	signature := module.GetSignature()

	baseModule := core.NewModule(signature)
	baseModule.ModuleType = "Parallel"
	baseModule.DisplayName = "" // Will be set by user or derived from context

	return &Parallel{
		BaseModule:  *baseModule,
		innerModule: module,
		options:     options,
	}
}

// WithName sets a semantic name for this Parallel instance.
func (p *Parallel) WithName(name string) *Parallel {
	p.DisplayName = name
	return p
}

// effectiveWorkers returns the actual worker count to use.
// If MaxWorkers is explicitly set (> 0), it's used directly.
// Otherwise, defaults to 100 workers (optimized for I/O-bound remote API calls).
// For local models (CPU-bound), users should set WithMaxWorkers(runtime.NumCPU()).
func (p *Parallel) effectiveWorkers() int {
	if p.options.MaxWorkers > 0 {
		return p.options.MaxWorkers
	}
	// Default to 100 workers for I/O-bound workloads (remote APIs)
	return 100
}

// ParallelOption is a function that configures ParallelOptions.
type ParallelOption func(*ParallelOptions)

// WithMaxWorkers sets the maximum number of concurrent workers.
func WithMaxWorkers(count int) ParallelOption {
	return func(opts *ParallelOptions) {
		if count > 0 {
			opts.MaxWorkers = count
		}
	}
}

// WithReturnFailures configures whether to return failed results.
func WithReturnFailures(returnFailures bool) ParallelOption {
	return func(opts *ParallelOptions) {
		opts.ReturnFailures = returnFailures
	}
}

// WithStopOnFirstError configures whether to stop on first error.
func WithStopOnFirstError(stopOnError bool) ParallelOption {
	return func(opts *ParallelOptions) {
		opts.StopOnFirstError = stopOnError
	}
}

// Process executes the inner module against multiple inputs in parallel.
func (p *Parallel) Process(ctx context.Context, inputs map[string]any, opts ...core.Option) (map[string]any, error) {
	logger := logging.GetLogger()
	ctx, span := core.StartSpan(ctx, "ParallelProcess")
	defer core.EndSpan(ctx)

	// Extract batch inputs - expect a special key "batch_inputs" containing slice of input maps
	batchInputs, ok := inputs["batch_inputs"].([]map[string]any)
	if !ok {
		// If not batch, treat as single input
		child, commit := predtrace.Child(ctx)
		result, err := p.innerModule.Process(child, inputs, opts...)
		if err == nil {
			commit()
		}
		return result, err
	}

	if len(batchInputs) == 0 {
		return map[string]any{"results": []map[string]any{}}, nil
	}

	effectiveWorkerCount := p.effectiveWorkers()
	logger.Debug(ctx, "Processing %d inputs in parallel with %d workers", len(batchInputs), effectiveWorkerCount)

	// Create worker pool
	workers := effectiveWorkerCount
	if workers > len(batchInputs) {
		workers = len(batchInputs)
	}

	// Channels for work distribution and result collection
	jobs := make(chan jobInput, len(batchInputs))
	results := make(chan ParallelResult, len(batchInputs))

	// Context for cancellation
	workerCtx, cancel := context.WithCancel(ctx)
	defer cancel()

	// Start workers
	var wg sync.WaitGroup
	commits := make([]func(), len(batchInputs))
	for i := 0; i < workers; i++ {
		wg.Add(1)
		go p.worker(workerCtx, &wg, jobs, results, commits, opts...)
	}

	// Send jobs
	go func() {
		defer func() {
			close(jobs)
			// Ensure goroutine cleanup on panic
			if r := recover(); r != nil {
				// Log panic but continue
				_ = r
			}
		}()

		for i, input := range batchInputs {
			select {
			case jobs <- jobInput{index: i, inputs: input}:
			case <-workerCtx.Done():
				return
			}
		}
	}()

	// Collect results
	go func() {
		defer func() {
			close(results)
			// Ensure goroutine cleanup on panic
			if r := recover(); r != nil {
				// Log panic but continue
				_ = r
			}
		}()

		wg.Wait()
	}()

	// Process results
	sortedResults := make([]ParallelResult, len(batchInputs))
	var firstError error

	for result := range results {
		sortedResults[result.Index] = result

		// Handle stop on first error
		if p.options.StopOnFirstError && result.Error != nil && firstError == nil {
			firstError = result.Error
			cancel() // Cancel remaining work
		}
	}

	if err := ctx.Err(); err != nil {
		span.WithError(err)
		return nil, err
	}

	// If we stopped on first error, return it
	if firstError != nil {
		span.WithError(firstError)
		return nil, errors.WithFields(
			errors.Wrap(firstError, errors.LLMGenerationFailed, "parallel execution failed"),
			errors.Fields{
				"module":     "Parallel",
				"batch_size": len(batchInputs),
			})
	}

	// Demo selection must follow input order, not worker completion order.
	for i, result := range sortedResults {
		if result.Success {
			commits[i]()
		}
	}

	// Format output based on options
	outputs := p.formatResults(sortedResults)

	span.WithAnnotation("batch_size", len(batchInputs))
	span.WithAnnotation("successful_results", p.countSuccessful(sortedResults))

	return outputs, nil
}

// jobInput represents a single job for the worker pool.
type jobInput struct {
	index  int
	inputs map[string]any
}

// worker processes jobs from the jobs channel.
func (p *Parallel) worker(ctx context.Context, wg *sync.WaitGroup, jobs <-chan jobInput, results chan<- ParallelResult, commits []func(), opts ...core.Option) {
	defer wg.Done()
	logger := logging.GetLogger()

	for {
		select {
		case job, ok := <-jobs:
			if !ok {
				return // Channel closed, worker done
			}

			// Create a fresh execution context for this job to avoid mutex contention.
			// All workers previously shared the same ExecutionState, causing lock contention
			// in StartSpan/EndSpan calls. Each job now gets its own ExecutionState while
			// still inheriting other context values (deadlines, trace IDs, etc.) from parent.
			jobCtx, commit := predtrace.Child(core.WithFreshExecutionState(ctx))
			commits[job.index] = commit

			// Process the job with isolated execution context
			logger.Debug(jobCtx, "Worker processing job %d", job.index)
			output, err := p.innerModule.Process(jobCtx, job.inputs, opts...)

			result := ParallelResult{
				Index:   job.index,
				Success: err == nil,
				Output:  output,
				Error:   err,
			}

			select {
			case results <- result:
			case <-ctx.Done():
				return
			}

		case <-ctx.Done():
			return // Context cancelled
		}
	}
}

// formatResults converts ParallelResult slice to output format.
// The outputs slice maintains the same length and order as the input batch,
// with nil placeholders for failed items to preserve index correspondence.
func (p *Parallel) formatResults(results []ParallelResult) map[string]any {
	outputs := make([]map[string]any, len(results))
	failures := make([]map[string]any, 0)

	for i, result := range results {
		if result.Success {
			outputs[i] = result.Output
		} else {
			outputs[i] = nil // Use nil to preserve order for failed items
			if p.options.ReturnFailures {
				errStr := "an unknown error occurred"
				if result.Error != nil {
					errStr = result.Error.Error()
				}
				failureInfo := map[string]any{
					"index": result.Index,
					"error": errStr,
				}
				failures = append(failures, failureInfo)
			}
		}
	}

	output := map[string]any{
		"results": outputs,
	}

	if p.options.ReturnFailures && len(failures) > 0 {
		output["failures"] = failures
	}

	return output
}

// countSuccessful returns the number of successful results.
func (p *Parallel) countSuccessful(results []ParallelResult) int {
	count := 0
	for _, result := range results {
		if result.Success {
			count++
		}
	}
	return count
}

// Clone copies the parallel options and clones the wrapped module.
func (p *Parallel) Clone() core.Module {
	return &Parallel{
		BaseModule:  *p.BaseModule.Clone().(*core.BaseModule),
		innerModule: p.innerModule.Clone(),
		options:     p.options, // Options are copied by value
	}
}

// GetInnerModule returns the wrapped module.
func (p *Parallel) GetInnerModule() core.Module {
	return p.innerModule
}

// GetSubModules returns the wrapped module.
func (p *Parallel) GetSubModules() []core.Module {
	return []core.Module{p.innerModule}
}

// SetLLM sets the LLM for both this module and the inner module.
func (p *Parallel) SetLLM(llm core.LLM) {
	p.BaseModule.SetLLM(llm)
	p.innerModule.SetLLM(llm)
}

// NewTypedParallel creates a new type-safe Parallel module from a typed signature.
// Typed modules use text-based parsing by default since they typically rely on prefixes.
func NewTypedParallel[TInput, TOutput any](innerModule core.Module, opts ...ParallelOption) *Parallel {
	// Note: We don't need to convert to legacy signature since NewParallel takes a Module directly

	parallel := NewParallel(innerModule, opts...)
	// Use clearer variable names for type display
	var i TInput
	var o TOutput
	parallel.DisplayName = fmt.Sprintf("TypedParallel[%T,%T]", i, o)

	return parallel
}
