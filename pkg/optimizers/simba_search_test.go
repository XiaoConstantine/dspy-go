package optimizers

import (
	"context"
	"testing"

	"github.com/XiaoConstantine/dspy-go/pkg/core"
	"github.com/XiaoConstantine/dspy-go/pkg/modules"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestReActDemoReplay(t *testing.T) {
	var prompt string
	s := newSIMBAScript(func(p string) string {
		prompt = p
		return "thought: checked the sum\naction: <action><tool_name>Finish</tool_name></action>\nanswer: 42"
	})
	r := modules.NewReAct(core.NewSignature([]core.InputField{{Name: "question"}}, []core.OutputField{{Field: core.NewField("answer")}}), nil, 2)
	r.SetLLM(s.promptModel.(core.LLM))
	base := core.NewProgramFromModule("agent", r)
	inputs := map[string]any{"question": "demo question"}
	query := map[string]any{"question": "next question"}

	t.Run("SIMBA replays the observed step", func(t *testing.T) {
		out, trace, err := simbaTraceForward(t.Context(), base, inputs)
		require.NoError(t, err)
		variant := base.Clone()
		applied, err := s.appendDemo(t.Context(), variant, simbaBucket{runs: []simbaRun{{prediction: out, trace: trace, score: 1}}}, 0, 1)
		require.NoError(t, err)
		require.True(t, applied)
		_, err = variant.Execute(t.Context(), query)
		require.NoError(t, err)
		assert.Contains(t, prompt, "question: demo question")
		assert.Contains(t, prompt, "thought: checked the sum\naction: <action><tool_name>Finish</tool_name></action>")
		assert.NotContains(t, prompt, "<nil>")
	})

	t.Run("Bootstrap replays the observed step", func(t *testing.T) {
		b := NewBootstrapFewShot(func(_, _ map[string]any, _ context.Context) bool { return true }, 1)
		variant, err := b.CompileLegacy(t.Context(), base, base, []map[string]any{inputs})
		require.NoError(t, err)
		_, err = variant.Execute(t.Context(), query)
		require.NoError(t, err)
		assert.Contains(t, prompt, "question: demo question")
		assert.Contains(t, prompt, "thought: checked the sum\naction: <action><tool_name>Finish</tool_name></action>")
		assert.NotContains(t, prompt, "<nil>")
	})

	t.Run("MIPRO task labels cannot demonstrate a text step", func(t *testing.T) {
		demo := core.Example{Inputs: inputs, Outputs: map[string]any{"answer": "42"}}
		variant := new(MIPRO).createCandidateProgram(base, map[string]any{"module_0_demos": 1.0}, [][]core.Example{nil, {demo}}, nil)
		predict := variant.Modules["agent"].(*modules.ReAct).Predict
		predict.SetInterceptors([]core.ModuleInterceptor{func(ctx context.Context, in map[string]any, info *core.ModuleInfo, next core.ModuleHandler, opts ...core.Option) (map[string]any, error) {
			assert.Empty(t, info.Demos, "middleware should see only demos used in the prompt")
			return next(ctx, in, opts...)
		}})
		_, err := variant.Execute(t.Context(), query)
		require.NoError(t, err)
		assert.Contains(t, prompt, "question: next question")
		assert.NotContains(t, prompt, "demo question")
		assert.Equal(t, []core.Example{demo}, predict.GetDemos())
	})
}

type simbaJSONModel struct{ *simbaScriptModel }

func (m *simbaJSONModel) Capabilities() []core.Capability {
	return []core.Capability{core.CapabilityJSON}
}

func (m *simbaJSONModel) GenerateWithJSON(ctx context.Context, _ string, _ ...core.GenerateOption) (map[string]any, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	return map[string]any{"answer": "target", "rationale": "checked", "reasoning": "checked", "provider_metadata": "not a demo field"}, nil
}

// Demos record a predictor's parsed fields, not raw JSON or provider metadata.
func TestSIMBADemosRecordParsedPredictorOutputs(t *testing.T) {
	for _, kind := range []string{"predict-json", "cot-json", "cot-text-fallback"} {
		t.Run(kind, func(t *testing.T) {
			s := newSIMBAScript(func(string) string { return "rationale: checked\nanswer: target" })
			sig := core.NewSignature([]core.InputField{{Name: "question"}}, []core.OutputField{{Name: "answer", Prefix: "answer:"}})
			var module core.Module
			if kind == "predict-json" {
				module = modules.NewPredict(sig).WithStructuredOutput()
			} else {
				module = modules.NewChainOfThought(sig).WithStructuredOutput()
			}
			if kind == "cot-text-fallback" {
				module.SetLLM(s.promptModel.(core.LLM))
			} else {
				module.SetLLM(&simbaJSONModel{s.promptModel.(*simbaScriptModel)})
			}
			base := core.NewProgramFromModule("task", module)
			out, trace, err := simbaTraceForward(t.Context(), base, map[string]any{"question": 0})
			require.NoError(t, err)
			variant := base.Clone()
			_, err = s.appendDemo(t.Context(), variant, simbaBucket{runs: []simbaRun{{prediction: out, trace: trace, score: 1}}}, 0, 1)
			require.NoError(t, err)
			demos := variant.Modules["task"].(core.DemoProvider).GetDemos()
			require.Len(t, demos, 1)
			assert.Equal(t, map[string]any{"question": 0}, demos[0].Inputs)
			want := map[string]any{"answer": "target"}
			if kind != "predict-json" {
				want["rationale"] = "checked"
			}
			assert.Equal(t, want, demos[0].Outputs)
		})
	}
}
