package optimizers

import (
	"fmt"
	"strings"
)

func (g *GEPA) buildReflectionMutationPrompt(candidate *GEPACandidate, evaluation *gepaCandidateEvaluation) string {
	caseEvidence := g.formatReflectionCaseEvidence(g.buildReflectionInput(evaluation))

	return fmt.Sprintf(`You are improving a GEPA instruction using reflection-guided evidence.

CURRENT INSTRUCTION: "%s"
MODULE: %s
CURRENT FITNESS: %.3f

EXAMPLE-LEVEL EVIDENCE:
%s

Infer the instruction's failures from these inputs, expected and actual outputs, traces, scores, and feedback. Rewrite the instruction to correct those failures while preserving behavior supported by successful cases.

Requirements:
1. Keep the same overall task and module intent.
2. Make the instruction more concrete, actionable, and failure-aware.
3. Do not mention reflection, evidence, scores, or candidates in the rewritten instruction.
4. Return only the rewritten instruction text.

REWRITTEN INSTRUCTION:`,
		candidate.Instruction,
		candidate.ModuleName,
		candidate.Fitness,
		caseEvidence)
}

func unwrapInstructionCodeFence(content string) string {
	content = strings.TrimSpace(content)
	start, end := strings.Index(content, "```"), strings.LastIndex(content, "```")
	if start < 0 || end <= start {
		return content
	}

	// Reflection models often surround the fenced proposal with chat prose.
	// Keep everything between the outer fences, including multiline steps.
	content = content[start+3 : end]
	if language, body, ok := strings.Cut(content, "\n"); ok && isInstructionFenceLanguage(strings.TrimSpace(language)) {
		content = body
	}
	return strings.TrimSpace(content)
}

func isInstructionFenceLanguage(line string) bool {
	if line == "" {
		return true
	}
	for _, r := range line {
		if (r < 'a' || r > 'z') && (r < 'A' || r > 'Z') && (r < '0' || r > '9') && r != '_' && r != '-' && r != '+' {
			return false
		}
	}
	return true
}

func stripLeadingNumberedMarker(line string) string {
	index := 0
	for index < len(line) && line[index] >= '0' && line[index] <= '9' {
		index++
	}
	if index == 0 || index >= len(line) || line[index] != '.' {
		return line
	}

	return strings.TrimSpace(line[index+1:])
}
