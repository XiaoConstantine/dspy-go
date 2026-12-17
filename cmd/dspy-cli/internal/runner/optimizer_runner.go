package runner

import (
	"context"
	"fmt"
	"os"
	"time"

	"github.com/XiaoConstantine/dspy-go/cmd/dspy-cli/internal/samples"
	"github.com/XiaoConstantine/dspy-go/pkg/core"
	"github.com/XiaoConstantine/dspy-go/pkg/llms"
	"github.com/XiaoConstantine/dspy-go/pkg/logging"
	"github.com/XiaoConstantine/dspy-go/pkg/modules"
	"github.com/XiaoConstantine/dspy-go/pkg/optimizers"
)

// OptimizerConfig holds configuration for running an optimizer
type OptimizerConfig struct {
	OptimizerName string
	DatasetName   string
	APIKey        string
	Provider      string
	Model         string
	BaseURL       string
	MaxExamples   int
	Verbose       bool
	SuppressLogs  bool           // Suppress console output for TUI mode
	Parameters    map[string]any // Optimizer-specific parameters
}

// RunResult holds the results of an optimizer run
type RunResult struct {
	OptimizerName   string
	DatasetName     string
	InitialAccuracy float64
	FinalAccuracy   float64
	ImprovementPct  float64
	Duration        time.Duration
	ExamplesUsed    int
	Success         bool
	ErrorMessage    string
}

// RunOptimizer eliminates all boilerplate and runs an optimizer with sample data
func RunOptimizer(config OptimizerConfig) (*RunResult, error) {
	startTime := time.Now()

	result := &RunResult{
		OptimizerName: config.OptimizerName,
		DatasetName:   config.DatasetName,
	}

	// Setup logging
	setupLogging(config.Verbose, config.SuppressLogs)

	// Create context
	ctx := core.WithExecutionState(context.Background())

	// Setup LLM
	if err := setupLLM(config); err != nil {
		result.ErrorMessage = fmt.Sprintf("LLM setup failed: %v", err)
		return result, err
	}

	// Get sample dataset
	dataset, exists := samples.GetSampleDataset(config.DatasetName)
	if !exists {
		result.ErrorMessage = fmt.Sprintf("unknown dataset: %s", config.DatasetName)
		return result, fmt.Errorf("unknown dataset: %s", config.DatasetName)
	}

	// Limit examples if requested
	examples := dataset.Examples
	if config.MaxExamples > 0 && len(examples) > config.MaxExamples {
		examples = examples[:config.MaxExamples]
	}
	result.ExamplesUsed = len(examples)

	// Create signature based on dataset and optimizer
	var signature core.Signature
	var module core.Module

	if config.OptimizerName == "mipro" {
		// Convert question/answer data to prompt/completion format for MIPRO
		for i := range examples {
			if question, ok := examples[i].Inputs["question"]; ok {
				examples[i].Inputs["prompt"] = question
				delete(examples[i].Inputs, "question")
			}
			if answer, ok := examples[i].Outputs["answer"]; ok {
				examples[i].Outputs["completion"] = answer
				delete(examples[i].Outputs, "answer")
			}
		}
		signature = createSignatureForMIPRO()
		module = modules.NewChainOfThought(signature)
	} else {
		signature = createSignature()
		module = modules.NewChainOfThought(signature)
	}

	// Test initial performance
	var initialAccuracy float64
	if config.OptimizerName == "mipro" {
		initialAccuracy = evaluateModuleMIPRO(ctx, module, examples)
	} else {
		initialAccuracy = evaluateModule(ctx, module, examples)
	}
	result.InitialAccuracy = initialAccuracy

	// Create optimizer
	optimizer, err := createOptimizer(config.OptimizerName)
	if err != nil {
		result.ErrorMessage = fmt.Sprintf("optimizer creation failed: %v", err)
		return result, err
	}

	// Create program
	var program core.Program
	if config.OptimizerName == "mipro" {
		// Create extractor module for MIPRO (2-module architecture)
		extractorSignature := core.NewSignature(
			[]core.InputField{{Name: "prompt"}},
			[]core.OutputField{{Field: core.NewField("completion")}},
		).WithInstruction("Extract the final numerical answer from the reasoning.")
		extractor := modules.NewChainOfThought(extractorSignature)

		program = core.NewProgramWithForwardFactory(
			map[string]core.Module{
				"cot":       module,
				"extractor": extractor,
			},
			func(modules map[string]core.Module) func(context.Context, map[string]any) (map[string]any, error) {
				return func(ctx context.Context, inputs map[string]any) (map[string]any, error) {
					cot := modules["cot"]
					extractor := modules["extractor"]

					cotResult, err := cot.Process(ctx, inputs)
					if err != nil {
						return nil, fmt.Errorf("chain of thought failed: %w", err)
					}

					extractorInput := map[string]any{
						"prompt": cotResult["completion"],
					}

					return extractor.Process(ctx, extractorInput)
				}
			},
		)
	} else {
		program = core.NewProgramWithForwardFactory(
			map[string]core.Module{
				"main": module,
			},
			func(modules map[string]core.Module) func(context.Context, map[string]any) (map[string]any, error) {
				return func(ctx context.Context, inputs map[string]any) (map[string]any, error) {
					return modules["main"].Process(ctx, inputs)
				}
			},
		)
	}

	// Split data for training/validation
	trainExamples, valExamples := splitDataset(examples)

	// Score the field the program predicts.
	scorer := exactMatchScorer("answer")
	if config.OptimizerName == "mipro" {
		scorer = exactMatchScorer("completion")
	}

	// Run optimization
	logger := logging.GetLogger()
	logger.Info(ctx, "Starting %s optimization with %d training examples...",
		config.OptimizerName, len(trainExamples))

	optimizedProgram, err := optimizer.CompileWithScorer(ctx, program, trainExamples, scorer)
	if err != nil {
		result.ErrorMessage = fmt.Sprintf("optimization failed: %v", err)
		return result, err
	}

	// Test final performance
	var finalAccuracy float64
	if config.OptimizerName == "mipro" {
		finalAccuracy = evaluateProgramMIPRO(ctx, optimizedProgram, valExamples)
	} else {
		finalAccuracy = evaluateProgram(ctx, optimizedProgram, valExamples)
	}
	result.FinalAccuracy = finalAccuracy

	// Calculate improvement
	if initialAccuracy > 0 {
		result.ImprovementPct = ((finalAccuracy - initialAccuracy) / initialAccuracy) * 100
	} else {
		result.ImprovementPct = finalAccuracy * 100
	}
	result.Duration = time.Since(startTime)
	result.Success = true

	return result, nil
}

func setupLogging(verbose bool, suppressLogs bool) {
	severity := logging.INFO
	if verbose {
		severity = logging.DEBUG
	}

	// If suppressing logs (TUI mode), use a no-op logger
	if suppressLogs {
		logger := logging.NewLogger(logging.Config{
			Severity: logging.ERROR,      // Only show critical errors
			Outputs:  []logging.Output{}, // No outputs
		})
		logging.SetLogger(logger)
		return
	}

	output := logging.NewConsoleOutput(true, logging.WithColor(true))
	logger := logging.NewLogger(logging.Config{
		Severity: severity,
		Outputs:  []logging.Output{output},
	})
	logging.SetLogger(logger)
}

func setupLLM(config OptimizerConfig) error {
	apiKey := config.APIKey

	// Auto-detect API key from environment if not provided
	if apiKey == "" {
		apiKey = os.Getenv("GEMINI_API_KEY")
		if apiKey == "" {
			apiKey = os.Getenv("GOOGLE_API_KEY")
		}
		if apiKey == "" {
			apiKey = os.Getenv("DSPY_API_KEY")
		}
	}

	provider := config.Provider
	if provider == "" {
		provider = "google"
	}

	modelID := config.Model
	if modelID == "" {
		modelID = string(core.ModelGoogleGeminiFlash)
	}

	llms.EnsureFactory()

	// Special handling for local/OpenAI-compatible providers with custom BaseURL
	if provider == "local" || (provider == "openai" && config.BaseURL != "") {
		baseURL := config.BaseURL
		if baseURL == "" {
			baseURL = "http://localhost:1234/v1" // Common default for LM Studio
		}
		if apiKey == "" {
			apiKey = "sk-dummy" // Local LLMs often don't need real keys
		}

		llm, err := llms.NewOpenAICompatible(provider, core.ModelID(modelID), baseURL, llms.WithAPIKey(apiKey))
		if err != nil {
			return err
		}
		core.SetDefaultLLM(llm)
		return nil
	}

	if apiKey == "" {
		return fmt.Errorf("API key required. Set GEMINI_API_KEY, GOOGLE_API_KEY, or DSPY_API_KEY environment variable")
	}

	return core.ConfigureDefaultLLM(apiKey, core.ModelID(modelID))
}

func createSignature() core.Signature {
	// Standard question->answer signature for most tasks
	return core.NewSignature(
		[]core.InputField{{Name: "question"}},
		[]core.OutputField{{Field: core.NewField("answer")}},
	)
}

func createSignatureForMIPRO() core.Signature {
	// MIPRO-compatible signature using prompt/completion format
	return core.NewSignature(
		[]core.InputField{{Name: "prompt"}},
		[]core.OutputField{{Field: core.NewField("completion")}},
	).WithInstruction("Think step by step to answer this question.")
}

func createOptimizer(name string) (core.ScorerCompiler, error) {
	switch name {
	case "bootstrap":
		return optimizers.NewBootstrapFewShot(nil, 3), nil
	case "mipro":
		return optimizers.NewMIPRO(
			nil,
			optimizers.WithMode(optimizers.LightMode),
			optimizers.WithNumTrials(3),
			optimizers.WithMiniBatchSize(2),
			optimizers.WithTPEGamma(0.25),
			optimizers.WithNumModules(2), // Match working example
			optimizers.WithMaxLabeledDemos(3),
			optimizers.WithNumCandidates(3),
		), nil
	case "simba":
		// A small search for a quick try: two rollouts per example.
		return optimizers.NewSIMBA(
			optimizers.WithSIMBABatchSize(2),
			optimizers.WithSIMBAMaxSteps(3),
			optimizers.WithSIMBANumCandidates(2),
		), nil
	case "gepa":
		config := optimizers.DefaultGEPAConfig()
		config.MaxGenerations = 2
		return optimizers.NewGEPA(config)
	case "copro":
		return optimizers.NewCOPRO(nil), nil
	default:
		return nil, fmt.Errorf("optimizer '%s' not yet implemented in CLI", name)
	}
}

// exactMatchScorer scores 1 when the prediction's field equals the example's
// expected string, and 0 otherwise. It keeps no state, so optimizers may call
// it concurrently.
func exactMatchScorer(field string) core.Scorer {
	return core.ScorerFunc(func(_ context.Context, example core.Example, prediction map[string]any) (float64, error) {
		expected, ok1 := example.Outputs[field].(string)
		predicted, ok2 := prediction[field].(string)
		if ok1 && ok2 && predicted == expected {
			return 1, nil
		}
		return 0, nil
	})
}

func splitDataset(examples []core.Example) ([]core.Example, []core.Example) {
	// Split 70/30 for train/validation
	splitPoint := int(float64(len(examples)) * 0.7)
	if splitPoint == 0 {
		splitPoint = 1
	}
	if splitPoint >= len(examples) {
		// If very small dataset, use all for both train and val
		return examples, examples
	}

	return examples[:splitPoint], examples[splitPoint:]
}

func evaluateModule(ctx context.Context, module core.Module, examples []core.Example) float64 {
	if len(examples) == 0 {
		return 0.0
	}

	correct := 0
	for _, example := range examples {
		result, err := module.Process(ctx, example.Inputs)
		if err != nil {
			continue
		}

		if predicted, ok := result["answer"].(string); ok {
			if expected, ok := example.Outputs["answer"].(string); ok {
				if predicted == expected {
					correct++
				}
			}
		}
	}

	return float64(correct) / float64(len(examples))
}

func evaluateProgram(ctx context.Context, program core.Program, examples []core.Example) float64 {
	if len(examples) == 0 {
		return 0.0
	}

	correct := 0
	for _, example := range examples {
		result, err := program.Execute(ctx, example.Inputs)
		if err != nil {
			continue
		}

		if predicted, ok := result["answer"].(string); ok {
			if expected, ok := example.Outputs["answer"].(string); ok {
				if predicted == expected {
					correct++
				}
			}
		}
	}

	return float64(correct) / float64(len(examples))
}

func evaluateModuleMIPRO(ctx context.Context, module core.Module, examples []core.Example) float64 {
	if len(examples) == 0 {
		return 0.0
	}

	correct := 0
	for _, example := range examples {
		result, err := module.Process(ctx, example.Inputs)
		if err != nil {
			continue
		}

		if predicted, ok := result["completion"].(string); ok {
			if expected, ok := example.Outputs["completion"].(string); ok {
				if predicted == expected {
					correct++
				}
			}
		}
	}

	return float64(correct) / float64(len(examples))
}

func evaluateProgramMIPRO(ctx context.Context, program core.Program, examples []core.Example) float64 {
	if len(examples) == 0 {
		return 0.0
	}

	correct := 0
	for _, example := range examples {
		result, err := program.Execute(ctx, example.Inputs)
		if err != nil {
			continue
		}

		if predicted, ok := result["completion"].(string); ok {
			if expected, ok := example.Outputs["completion"].(string); ok {
				if predicted == expected {
					correct++
				}
			}
		}
	}

	return float64(correct) / float64(len(examples))
}
