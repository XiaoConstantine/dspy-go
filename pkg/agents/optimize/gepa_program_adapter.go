package optimize

import (
	"context"
	"fmt"
	"maps"
	"regexp"
	"sort"
	"strings"
)

const gepaProgramOutputScoreKey = "score"

var intArtifactInstructionPattern = regexp.MustCompile(`\b\d+\b`)

type artifactProgramKind int

const (
	artifactProgramKindText artifactProgramKind = iota
	artifactProgramKindInt
)

type artifactProgramSpec struct {
	moduleName string
	kind       artifactProgramKind
	textKey    ArtifactKey
	intKey     string
	intPlan    *IntMutationConfig
}

func (o *GEPAAgentOptimizer) buildArtifactProgramSpecs(seed AgentArtifacts) ([]artifactProgramSpec, error) {
	textKeys := o.config.resolveArtifactKeys(seed)
	intPlans := o.config.normalizedIntMutationPlans()
	intKeys := sortedIntArtifactKeys(intPlans)
	if len(textKeys) == 0 && len(intKeys) == 0 {
		return nil, fmt.Errorf("optimize: seed artifacts must include at least one optimizable artifact")
	}

	specs := make([]artifactProgramSpec, 0, len(textKeys)+len(intKeys))
	for _, key := range textKeys {
		specs = append(specs, artifactProgramSpec{
			moduleName: string(key),
			kind:       artifactProgramKindText,
			textKey:    key,
		})
	}
	for _, key := range intKeys {
		plan := intPlans[key]
		planCopy := plan
		specs = append(specs, artifactProgramSpec{
			moduleName: intArtifactModuleName(key),
			kind:       artifactProgramKindInt,
			intKey:     key,
			intPlan:    &planCopy,
		})
	}

	sort.Slice(specs, func(i, j int) bool { return specs[i].moduleName < specs[j].moduleName })
	return specs, nil
}

func (o *GEPAAgentOptimizer) evaluateArtifactsOnExample(ctx context.Context, artifacts AgentArtifacts, example AgentExample) *EvalResult {
	agent, err := o.MaterializeAgent(artifacts)
	if err != nil {
		return evaluationFailureResult(err)
	}

	result, err := o.evaluator.Evaluate(ctx, agent, example)
	if err != nil {
		return evaluationFailureResult(err)
	}
	if result == nil {
		return evaluationFailureResult(fmt.Errorf("nil evaluation result"))
	}
	return result
}

func buildProgramOutputs(result *EvalResult) map[string]any {
	outputs := map[string]any{
		gepaProgramOutputScoreKey: 0.0,
	}
	if result == nil {
		return outputs
	}

	outputs[gepaProgramOutputScoreKey] = result.Score
	if result.SideInfo == nil {
		return outputs
	}

	if len(result.SideInfo.FailedTests) > 0 {
		outputs["failed_tests"] = append([]string(nil), result.SideInfo.FailedTests...)
	}
	if len(result.SideInfo.PassedTests) > 0 {
		outputs["passed_tests"] = append([]string(nil), result.SideInfo.PassedTests...)
	}
	if toolCalls := toolCallCount(result.SideInfo); toolCalls >= 0 {
		outputs["tool_calls"] = toolCalls
	}
	if result.SideInfo.LatencyMS > 0 {
		outputs["latency_ms"] = result.SideInfo.LatencyMS
	}
	if totalTokens := tokenCount(result.SideInfo.Tokens); totalTokens > 0 {
		outputs["total_tokens"] = totalTokens
	}
	if result.SideInfo.Diagnostics != nil {
		if answer, ok := result.SideInfo.Diagnostics["final_answer"].(string); ok && strings.TrimSpace(answer) != "" {
			outputs["final_answer"] = answer
		}
		if fraction, ok := result.SideInfo.Diagnostics["verifier_pass_fraction"]; ok {
			outputs["verifier_pass_fraction"] = fraction
		}
		if summary := diagnosticString(result.SideInfo.Diagnostics, "execution_error", "evaluation_error", "comparison_error"); summary != "" {
			outputs["error"] = summary
		}
	}
	if result.SideInfo.Trace != nil {
		outputs["trace_status"] = string(result.SideInfo.Trace.Status)
		outputs["termination"] = result.SideInfo.Trace.TerminationCause
		outputs["trace_summary"] = summarizeAgentTrace(result.SideInfo.Trace)
		if evidence := buildRichTraceEvidence(result.SideInfo.Trace, result.SideInfo); len(evidence) > 0 {
			outputs["trace_evidence"] = evidence
		}
	}
	return outputs
}

func (s artifactProgramSpec) instruction(artifacts AgentArtifacts) string {
	switch s.kind {
	case artifactProgramKindText:
		return artifacts.Text[s.textKey]
	case artifactProgramKindInt:
		return formatIntArtifactInstruction(s.intKey, artifacts.Int[s.intKey], s.intPlan)
	default:
		return ""
	}
}

func intArtifactModuleName(key string) string {
	return "__int__:" + strings.TrimSpace(key)
}

func formatIntArtifactInstruction(key string, value int, plan *IntMutationConfig) string {
	if value <= 0 && plan != nil {
		value = plan.Min
	}
	if value <= 0 {
		value = 1
	}
	return fmt.Sprintf("Set %s to %d.", key, value)
}

func parseIntArtifactInstruction(key, instruction string, fallback int, plan *IntMutationConfig) int {
	value := fallback
	if value <= 0 && plan != nil {
		value = plan.Min
	}
	if value <= 0 {
		value = 1
	}

	match := intArtifactInstructionPattern.FindString(strings.TrimSpace(instruction))
	if match == "" {
		return clampIntArtifactValue(value, plan)
	}

	parsed, err := toInt(match)
	if err != nil {
		return clampIntArtifactValue(value, plan)
	}
	return clampIntArtifactValue(parsed, plan)
}

func clampIntArtifactValue(value int, plan *IntMutationConfig) int {
	if plan == nil {
		if value <= 0 {
			return 1
		}
		return value
	}
	if value < plan.Min {
		value = plan.Min
	}
	if value > plan.Max {
		value = plan.Max
	}
	return value
}

func sortedIntArtifactKeys(plans map[string]IntMutationConfig) []string {
	if len(plans) == 0 {
		return nil
	}

	keys := make([]string, 0, len(plans))
	for key := range plans {
		if strings.TrimSpace(key) == "" {
			continue
		}
		keys = append(keys, key)
	}
	sort.Strings(keys)
	return keys
}

func cloneAgentExample(example AgentExample) AgentExample {
	return AgentExample{
		ID:       example.ID,
		Inputs:   maps.Clone(example.Inputs),
		Outputs:  maps.Clone(example.Outputs),
		Metadata: maps.Clone(example.Metadata),
	}
}

func diagnosticString(diagnostics map[string]any, keys ...string) string {
	for _, key := range keys {
		if value, ok := diagnostics[key].(string); ok && strings.TrimSpace(value) != "" {
			return value
		}
	}
	return ""
}

func metricScoreValue(raw any) (float64, error) {
	switch value := raw.(type) {
	case float64:
		return value, nil
	case float32:
		return float64(value), nil
	case int:
		return float64(value), nil
	case int32:
		return float64(value), nil
	case int64:
		return float64(value), nil
	default:
		return 0, fmt.Errorf("unsupported score type %T", raw)
	}
}
