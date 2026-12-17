# SIMBA Optimizer Example

This example runs **SIMBA (Stochastic Introspective Mini-Batch Ascent)** on GSM8K questions and compares the original and optimized programs.

## What SIMBA Does

Go's SIMBA runs the search of DSPy 3.5.0's SIMBA. Each step:

1. Takes the next mini-batch of a shuffled pass over the training set.
2. Runs every example `num_candidates` times, each run on a parent sampled from the best programs so far plus the original. `Predict` applies temperature 1 and a rollout ID over module defaults unless the call overrides them.
3. Picks the examples whose runs differ most. For each, it builds a proposal from a sampled parent that drops a few demos, then either adds the best run's calls as demos or asks the model to contrast the best and worst runs and appends its advice to each predictor's instruction.
4. Scores every proposal on the mini-batch at the program's normal settings and keeps the best as the step's winner.

After the last step it scores the original and evenly spaced step winners on the whole training set and returns the best.

## How to Run

1. **Set up your API key** for your LLM provider (e.g., Google Gemini):
   ```bash
   export GOOGLE_API_KEY="your-api-key-here"
   ```

2. **Run the example**:
   ```bash
   go run main.go -api-key="$GOOGLE_API_KEY"
   ```

## What You'll See

- The program before and after optimization.
- Each step's mean rollout score, number of proposals, and best proposal score.
- The best full training-set score, then accuracy on held-out questions for both programs.

## Configuration Options

```go
optimizer := optimizers.NewSIMBA(
    optimizers.WithSIMBABatchSize(8),        // Mini-batch size (default 32)
    optimizers.WithSIMBAMaxSteps(10),        // Steps (default 8)
    optimizers.WithSIMBANumCandidates(6),    // Rollouts per example; up to 7 proposals per step (default 6)
    optimizers.WithSamplingTemperature(0.2), // Parent sampling temperature (default 0.2)
    optimizers.WithSIMBAMaxDemos(4),         // How fast proposals drop demos; 0 disables demo proposals (default 4)
)
```

A larger batch gives each step more evidence. More candidates give more rollouts per example and more proposals per step, at a proportional cost in model calls.
