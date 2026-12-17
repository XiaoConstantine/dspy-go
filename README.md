# DSPy-Go

[![Go Report Card](https://goreportcard.com/badge/github.com/XiaoConstantine/dspy-go)](https://goreportcard.com/report/github.com/XiaoConstantine/dspy-go)
[![codecov](https://codecov.io/gh/XiaoConstantine/dspy-go/graph/badge.svg?token=GGKRLMLXJ9)](https://codecov.io/gh/XiaoConstantine/dspy-go)
[![Go Reference](https://pkg.go.dev/badge/github.com/XiaoConstantine/dspy-go)](https://pkg.go.dev/github.com/XiaoConstantine/dspy-go)

## What is DSPy-Go?

DSPy-Go is a native Go implementation of the DSPy framework, bringing systematic prompt engineering and automated reasoning capabilities to Go applications. Build reliable LLM applications through composable modules and workflows.

**[Full Documentation](https://xiaocui.me/dspy-go/)** | **[API Reference](https://pkg.go.dev/github.com/XiaoConstantine/dspy-go)** | **[Examples](examples/)**

### Key Features

| Feature | Description |
|---------|-------------|
| **Modular Architecture** | Compose simple, reusable components into complex applications |
| **Multiple LLM Providers** | Anthropic, OpenAI, Google Gemini, Ollama, LlamaCPP, and more |
| **Advanced Modules** | Predict, ChainOfThought, ReAct, RLM, Refine, Parallel |
| **Intelligent Agents** | ReAct patterns, ACE framework for self-improving agents |
| **A2A Protocol** | Multi-agent orchestration with hierarchical composition |
| **Smart Tool Management** | Bayesian selection, chaining, composition, MCP integration |
| **Quality Optimizers** | GEPA, MIPRO, SIMBA, BootstrapFewShot, COPRO |
| **Structured Output** | JSON structured output and XML adapters with security controls |

## Installation

```bash
go get github.com/XiaoConstantine/dspy-go
```

Upgrading an existing program? See [Migrating to predictor-based optimization](#migrating-to-predictor-based-optimization) for changes to typed outputs, ReAct demonstrations, and custom modules.

## Quick Start

### CLI (Zero Code)

```bash
cd cmd/dspy-cli && go build -o dspy-cli
export GEMINI_API_KEY="your-api-key"

./dspy-cli list                           # See all optimizers
./dspy-cli try mipro --dataset gsm8k      # Test optimizer instantly
./dspy-cli view session.jsonl --stats     # View RLM session logs
```

**[CLI Documentation](cmd/dspy-cli/README.md)**

### Programming

```go
package main

import (
    "context"
    "fmt"
    "github.com/XiaoConstantine/dspy-go/pkg/core"
    "github.com/XiaoConstantine/dspy-go/pkg/llms"
    "github.com/XiaoConstantine/dspy-go/pkg/modules"
)

func main() {
    // Configure LLM
    llm, err := llms.NewGeminiLLM("", core.ModelGoogleGeminiPro)
    if err != nil {
        panic(err)
    }
    core.SetDefaultLLM(llm)

    // Create signature and module
    signature := core.NewSignature(
        []core.InputField{{Field: core.NewField("question")}},
        []core.OutputField{{Field: core.NewField("answer")}},
    )
    cot := modules.NewChainOfThought(signature)

    // Execute
    result, _ := cot.Process(context.Background(), map[string]interface{}{
        "question": "What is the capital of France?",
    })
    fmt.Println(result["answer"])
}
```

Prefer helper functions such as `core.SetDefaultLLM`, `core.SetTeacherLLM`, and `core.GetConcurrencyLevel` over mutating `core.GlobalConfig` directly.

Modules resolve their model at execution time in this order: module-local via `SetLLM`, request-local via `core.WithRuntime`, then the package default configured with `core.SetDefaultLLM`.

## Core Concepts

### Signatures
Define input/output contracts for modules:
```go
signature := core.NewSignature(
    []core.InputField{{Field: core.NewField("question", core.WithDescription("Question to answer"))}},
    []core.OutputField{{Field: core.NewField("answer", core.WithDescription("Detailed answer"))}},
).WithInstruction("Answer accurately and concisely.")
```

### Modules

| Module | Description |
|--------|-------------|
| `Predict` | Direct prediction |
| `ChainOfThought` | Step-by-step reasoning |
| `ReAct` | Reasoning + tool use |
| `RLM` | Large context exploration via REPL |
| `Refine` | Quality improvement through iteration |
| `Parallel` | Concurrent batch processing |

### Structured Output
```go
// JSON structured output
cot := modules.NewChainOfThought(signature).WithStructuredOutput()

// XML output
predict := modules.NewPredict(signature).WithXMLOutput(interceptors.DefaultXMLConfig())
```

`Predict.Process` runs configured interceptors in every output mode. Choose the format before installing middleware such as caching or retries. `GetInterceptors()` now returns only user middleware. Passing an empty list to `ProcessWithInterceptors` skips that middleware while keeping XML and structured output enabled.

Multimodal streaming requires a provider that implements `StreamGenerateWithContent`. Predict sends the current input as media and renders demonstration media as text descriptions.

**[Core Concepts Guide](https://xiaocui.me/dspy-go/docs/guides/core-concepts/)**

## Migrating to predictor-based optimization

### Mark outputs the model may omit

Replace `core.NewTypedSignature[In, Out]().ToLegacySignature()` and its cached variant with `core.SignatureOf[In, Out]()`. It returns a regular `core.Signature`. If you only need a predictor, `modules.NewTypedPredict[In, Out]()` derives the signature for you.

`core.ProcessTypedWithValidation` now returns an error if a non-optional output is missing or nil. Field names default to lowercase. Use a pointer to distinguish an omitted value from a supplied zero value, or mark a value field optional if its zero value is sufficient.

```go
type In struct{ Question string }
type Out struct {
    Answer string `dspy:",required"`      // Also rejects an empty string.
    Note   *string                       // Omitted: nil. Supplied "": pointer to "".
    Count  int    `dspy:"count,optional"` // Omitted: 0.
}

predict := modules.NewTypedPredict[In, Out]()
```

For this example, `{"answer":"Paris"}` passes validation. Changing `Note` to an untagged `string` makes the same response fail because `note` is missing. Explicitly required numeric and boolean fields accept `0` and `false`.

### Give ReAct examples of complete steps

`ReAct.GetSignature()` now returns the task signature. The text loop adds its protocol fields at execution time and skips demonstrations without both `thought` and `action`, including question/answer pairs from labeled datasets. Use BootstrapFewShot or SIMBA to capture actual steps, or include the step outputs yourself:

```go
agent := modules.NewReAct(core.SignatureOf[In, Out](), nil, 2)
agent.Predict.SetDemos([]core.Example{{
    Inputs: map[string]any{"question": "Capital of France?"},
    Outputs: map[string]any{
        "thought": "I can answer directly.",
        "action":  "<action><tool_name>Finish</tool_name></action>",
        "answer":  "Paris",
    },
}})
```

The text loop leaves the stored examples intact. The native tool-calling loop can still use task-only examples.

### Migrate SIMBA to DSPy 3.5.0's search

SIMBA now runs the search of DSPy 3.5.0's SIMBA and matches all 20 decisions recorded from it in `pkg/optimizers/testdata/simba_dspy350`. Each step runs every minibatch example `NumCandidates` times, builds up to `NumCandidates+1` demo or advice proposals from the examples whose runs differ most, and keeps the best on the minibatch. After the last step it scores the baseline and evenly spaced step winners on the full dataset and returns the best.

- **`NumCandidates` now means DSPy's `num_candidates`:** rollouts per example and parent pool size, with up to one more proposal per step. It no longer counts the incumbent. The default of 6 now yields up to 7 proposals per step instead of 5, and values of 1 are valid.
- **Removed options:** `WithFastMode`, `WithSIMBAStrategyMode`, `WithSIMBAStrategyRatio`, `WithSIMBADemoScoreThreshold`, `WithBucketSorting`, `WithBucketSortingCriteria`, and `WithBucketSortingWeights`, along with `WithPipelineProcessing` and `WithPipelineBufferSize`.
- **Removed `SIMBAConfig` fields:** `IntrospectionFrequency`, `ConvergenceThreshold`, `MinImprovementRatio`, `MaxGoroutines`, `StrategyMode`, `StrategyRatio`, `DemoScoreThreshold`, `UseBucketSorting`, `BucketSortingCriteria`, `BucketSortingWeights`, `EarlyStoppingPatience`, `EarlyStoppingThreshold`, `FastMode`, `DisableTrajectoryTracking`, `DisableRuleGeneration`, `DisableInstructionPerturbation`, `UsePipelineProcessing`, and `PipelineBufferSize`. Delete their keys from saved JSON configs.
- **Removed behavior:** temperature decay, 30% exploratory winners, instruction rewrites, introspection, early stopping, and scoring every winner on the full dataset during the search. Demos now need a score above the batch's 10th percentile rather than an absolute threshold, so a batch where every run scores the same adds none. `MaxDemos` sets how fast proposals drop demos rather than a hard cap; `0` disables demo proposals.
- **Removed types:** `Trajectory`, `SIMBAPredictorTrace`, `CandidateResult`, `CandidateMetadata`, `IntrospectionResult`, `StrategyType`, `InstructionPerturbation`, and `RuleGeneration`. `SIMBAState` keeps `CurrentStep`, `BestScore`, `BestProgram`, `PerformanceLog`, and `StartTime`. Each `StepResult` reports the step's batch size, mean rollout score, proposal scores, and duration.

During rollouts, `Predict` applies temperature 1 and rollout IDs 0 to `NumCandidates-1` over module defaults, including on nested predictors. **Explicit per-call options take precedence.** For example, `Refine` keeps its per-attempt temperature and still receives the rollout ID. Direct LLM calls that bypass `Predict` keep their own settings. Proposals and final validation run at deployment settings. Rollout IDs repeat every step, as in DSPy, so a cache can replay the same samples for the same prompt.

For advice, configure a teacher or default LLM. Without one, SIMBA warns that advice is unavailable. If you disable demos with `WithSIMBAMaxDemos(0)`, search requires that model and returns an error before the first rollout if it is missing.

**Remove `WithSIMBAEvalPolicy`, `SIMBAConfig.EvalPolicy`, and the saved `eval_policy` key.** A negative, NaN, or infinite score returned without an error stops compilation. If a judge cannot score an example, return an error from `core.Scorer` instead. SIMBA logs failure counts by phase and excludes failed rollouts from demos, feedback, and percentiles. When ranking programs, a failure counts as zero in the full denominator. A valid zero can win. A proposal or finalist with no valid scores cannot. A step with no eligible proposal contributes no winner and the search continues.

If an entire rollout step fails or no finalist can be scored, SIMBA returns the original program and wraps the underlying error. Cancellation returns the context error and the best completed full-dataset result so far, or the original if none completed. See the [DSPy comparison](pkg/optimizers/testdata/simba_dspy350/README.md) for the scope of the offline checks and differences in model handling.

### Expose the predictors your program calls

- For one module, use `core.NewProgramFromModule("qa", predict)`. For custom control flow, use `core.NewProgramWithForwardFactory` and call the modules provided to the factory. A closure passed to `core.NewProgram` keeps calling the originals after cloning, so optimizers reject it.
- For a custom wrapper, return the actual children from `GetSubModules() []core.Module` and clone mutable children independently in `Clone()`. Implementing `SetSignature` alone no longer makes a module trainable. Optimizers tune nested `*modules.Predict` instances, including ReAct's step and fallback predictors.
- For GEPA, use `CompileWithScorer` for programs or `optimizers.SearchTexts` for named text. Remove `ReflectionDepth` and calls to the former population-step and multi-objective APIs. Checkpoints no longer include execution traces.
- Replace prediction observers with module interceptors for application logging. Optimizers collect demonstrations internally. Bootstrap keeps passing examples in training order, including successful JSON retries.

## Documentation

| Guide | Description |
|-------|-------------|
| **[Getting Started](https://xiaocui.me/dspy-go/docs/guides/getting-started/)** | Installation and first program |
| **[Core Concepts](https://xiaocui.me/dspy-go/docs/guides/core-concepts/)** | Signatures, Modules, Programs |
| **[Building Agents](https://xiaocui.me/dspy-go/docs/guides/agents/)** | ReAct, ACE framework, memory |
| **[A2A Protocol](https://xiaocui.me/dspy-go/docs/guides/a2a-protocol/)** | Multi-agent orchestration |
| **[RLM Module](https://xiaocui.me/dspy-go/docs/guides/rlm/)** | Large context exploration |
| **[XML Adapters](https://xiaocui.me/dspy-go/docs/guides/xml-adapters/)** | Structured output parsing |
| **[Tool Management](https://xiaocui.me/dspy-go/docs/guides/tools/)** | Smart registry, chaining, MCP |
| **[Optimizers](https://xiaocui.me/dspy-go/docs/guides/optimizers/)** | GEPA, MIPRO, SIMBA, Bootstrap |

## Examples

### Agent Frameworks
- **[ace_basic](examples/ace_basic/)** - Self-improving agents with ACE
- **[a2a_composition](examples/a2a_composition/)** - Multi-agent deep research
- **[agents](examples/agents/)** - ReAct patterns and orchestration
- **[parallel_search](examples/parallel_search/)** - Keyless web search and page fetch through MCP

### Modules
- **[rlm](examples/rlm/)** - Large context exploration
- **[rlm_context_policy](examples/rlm_context_policy/)** - Compare `full`, `checkpointed`, and `adaptive` replay
- **[rlm_subrlm_budgets](examples/rlm_subrlm_budgets/)** - Deterministic sub-RLM direct/total budget demo
- **[xml_adapter](examples/xml_adapter/)** - XML structured output
- **[parallel](examples/parallel/)** - Batch processing
- **[refine](examples/refine/)** - Quality improvement
- **[typesafe_decide](examples/typesafe_decide/)** - Experimental TypeSafe decision gate composed with ChainOfThought; includes offline replay
- **[typesafe_threshold_tuning](examples/typesafe_threshold_tuning/)** - Two-sided calibration policy with a held-out replay split
- **[typesafe_cascade](examples/typesafe_cascade/)** - Jev-first decisions with selective Predict escalation
- **[typesafe_vs_predict](examples/typesafe_vs_predict/)** - Head-to-head Decide and Predict comparison harness

### Optimization
- **[rlm_oolong_gepa](examples/rlm_oolong_gepa/)** - Optimize an adaptive RLM agent, save the optimized program, restore it, and replay it

### Tools
- **[smart_tool_registry](examples/smart_tool_registry/)** - Intelligent tool selection
- **[tool_chaining](examples/tool_chaining/)** - Pipeline building
- **[tool_composition](examples/tool_composition/)** - Composite tools

### Optimizers
- **[mipro](examples/others/mipro/)** - TPE-based optimization
- **[simba](examples/others/simba/)** - Introspective learning
- **[gepa](examples/others/gepa/)** - Evolutionary optimization

## LLM Providers

```go
// Anthropic Claude
llm, _ := llms.NewLLM("api-key", core.ModelAnthropicSonnet)

// Google Gemini
llm, _ := llms.NewLLM("api-key", core.ModelGoogleGeminiFlash)

// OpenAI
llm, _ := llms.NewLLM("api-key", core.ModelOpenAIGPT4o)

// Ollama (local)
llm, _ := llms.NewLLM("", core.ModelOllamaLlama3_8B)

// OpenAI-compatible (LiteLLM, LocalAI, etc.)
llm, _ := llms.NewOpenAICompatible("litellm", core.ModelOpenAIGPT4,
    "http://localhost:4000",
    llms.WithAPIKey("api-key"),
)
```

`pkg/llms` originally implemented provider protocols because OpenAI,
Anthropic, and Google did not yet offer mature Go SDKs. Maintaining those
rapidly changing protocols is not DSPy's core responsibility now that the Go
ecosystem has caught up, so provider wire protocols and model metadata are
supplied by [`llm-go`](https://github.com/XiaoConstantine/llm-go).

`pkg/llms` remains as the compatibility adapter for dspy-go's `core.LLM`
interface. llm-go owns generation, streaming, structured output, and tool
calls. Because embeddings remain part of `core.LLM`, dspy-go retains its
Gemini and OpenAI-compatible embedding clients. Ollama and llama.cpp must
expose an OpenAI-compatible endpoint.

OpenAI Codex subscription generation is also available through llm-go via
`llms.NewOpenAICodexLLM`. The application owns OAuth login, token refresh, and
credential storage; dspy-go does not provide an interactive auth subsystem.

**[Providers Reference](https://xiaocui.me/dspy-go/docs/reference/providers/)**

## Community

- **Documentation**: [xiaocui.me/dspy-go](https://xiaocui.me/dspy-go/)
- **API Reference**: [pkg.go.dev](https://pkg.go.dev/github.com/XiaoConstantine/dspy-go)
- **Example App**: [Maestro](https://github.com/XiaoConstantine/maestro) - Code review agent

## License

DSPy-Go is released under the MIT License. See the [LICENSE](LICENSE) file for details.
