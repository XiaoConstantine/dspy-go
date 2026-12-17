package optimizers

import (
	"context"
	"encoding/json"
	"fmt"
	"maps"
	"math"
	"math/rand"
	"slices"
	"sort"
	"strings"
	"unicode/utf8"

	"github.com/XiaoConstantine/dspy-go/pkg/core"
	"github.com/XiaoConstantine/dspy-go/pkg/internal/predtrace"
)

// simbaWinner is a step's minibatch winner. Pool programs never change.
type simbaWinner struct {
	pool int // Index into simbaSearch.programs.
	step int // -1 for the baseline.
}

type simbaSearch struct {
	programs []core.Program // Entry zero is the baseline.
	scores   []float64      // Each program's mean minibatch score at registration.
	winners  []simbaWinner  // The baseline, then each step's minibatch winner.
	order    []int          // The current epoch's shuffled example order.
	next     int            // Position of the next minibatch in order.
	// validated holds the indices into winners scored on the full dataset.
	validated []int
}

// nextBatch walks a shuffled epoch, reshuffling when the rest of it cannot
// fill a batch. A batch larger than the dataset is the whole dataset.
func (s *simbaSearch) nextBatch(rng *rand.Rand, examples []core.Example, size int) []core.Example {
	size = min(size, len(examples))
	if s.next+size > len(s.order) {
		rng.Shuffle(len(s.order), func(i, j int) { s.order[i], s.order[j] = s.order[j], s.order[i] })
		s.next = 0
	}
	batch := make([]core.Example, size)
	for i, index := range s.order[s.next : s.next+size] {
		batch[i] = examples[index]
	}
	s.next += size
	return batch
}

// topPrograms is DSPy's top_k_plus_baseline: the k best mean scores, earlier
// programs first among ties, with the baseline replacing the last.
func (s *simbaSearch) topPrograms(k int) []int {
	indices := make([]int, len(s.programs))
	for i := range indices {
		indices[i] = i
	}
	sort.SliceStable(indices, func(i, j int) bool { return s.scores[indices[i]] > s.scores[indices[j]] })
	indices = indices[:min(k, len(indices))]
	if len(indices) > 0 && !slices.Contains(indices, 0) {
		indices[len(indices)-1] = 0
	}
	return indices
}

// simbaSoftmax returns the probability of each score at temperature, after
// subtracting the maximum, so large scores cannot overflow. A temperature of
// zero or less puts all weight on the first maximum.
func simbaSoftmax(scores []float64, temperature float64) []float64 {
	probs := make([]float64, len(scores))
	best := 0
	for i, score := range scores {
		if score > scores[best] {
			best = i
		}
	}
	if temperature <= 0 || math.IsInf(scores[best], 0) {
		probs[best] = 1
		return probs
	}
	var total float64
	for i, score := range scores {
		probs[i] = math.Exp((score - scores[best]) / temperature)
		total += probs[i]
	}
	for i := range probs {
		probs[i] /= total
	}
	return probs
}

func simbaChoose(rng *rand.Rand, probs []float64) int {
	r := rng.Float64()
	for i, prob := range probs {
		if r < prob {
			return i
		}
		r -= prob
	}
	return len(probs) - 1
}

func (s *SIMBA) parentDistribution() ([]int, []float64) {
	programs := s.search.topPrograms(s.config.NumCandidates)
	scores := make([]float64, len(programs))
	for i, program := range programs {
		scores[i] = s.search.scores[program]
	}
	return programs, simbaSoftmax(scores, s.config.SamplingTemperature)
}

func usableScores(runs []simbaRun) []float64 {
	var scores []float64
	for _, run := range runs {
		if run.usable() {
			scores = append(scores, run.score)
		}
	}
	return scores
}

// simbaPercentile uses NumPy's default linear method. Rounding can differ.
func simbaPercentile(scores []float64, q float64) float64 {
	if len(scores) == 0 {
		return math.NaN()
	}
	sorted := slices.Sorted(slices.Values(scores))
	position := float64(len(sorted)-1) * q / 100
	low := int(math.Floor(position))
	high := min(low+1, len(sorted)-1)
	t := position - float64(low)
	a, b := sorted[low], sorted[high]
	if t >= 0.5 {
		return b - (b-a)*(1-t)
	}
	return a + (b-a)*t
}

type simbaBucket struct {
	runs                     []simbaRun // Best first.
	gap, maxScore, maxAvgGap float64
}

// simbaBuckets groups each example's usable rollouts, best first, and orders
// the groups by max-to-min gap, then max score, then max-to-average gap.
func simbaBuckets(runs []simbaRun, batchSize int) []simbaBucket {
	var buckets []simbaBucket
	for j := range batchSize {
		var bucket []simbaRun
		for i := j; i < len(runs); i += batchSize {
			if runs[i].usable() {
				bucket = append(bucket, runs[i])
			}
		}
		if len(bucket) == 0 {
			continue
		}
		sort.SliceStable(bucket, func(a, b int) bool { return bucket[a].score > bucket[b].score })
		var total float64
		for _, run := range bucket {
			total += run.score
		}
		best, worst := bucket[0].score, bucket[len(bucket)-1].score
		buckets = append(buckets, simbaBucket{runs: bucket, gap: best - worst, maxScore: best,
			maxAvgGap: best - total/float64(len(bucket))})
	}
	sort.SliceStable(buckets, func(i, j int) bool {
		a, b := buckets[i], buckets[j]
		if a.gap != b.gap {
			return a.gap > b.gap
		}
		if a.maxScore != b.maxScore {
			return a.maxScore > b.maxScore
		}
		return a.maxAvgGap > b.maxAvgGap
	})
	return buckets
}

// propose builds up to NumCandidates+1 proposals from the buckets in order.
// A proposal whose strategy declines is kept unchanged except for dropped
// demos; one whose strategy fails is skipped.
func (s *SIMBA) propose(ctx context.Context, draw func() core.Program, buckets []simbaBucket, usable []float64) ([]core.Program, error) {
	p10, p90 := simbaPercentile(usable, 10), simbaPercentile(usable, 90)
	var candidates []core.Program
	for _, bucket := range buckets {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		program := draw()
		s.dropDemos(program)
		strategy := s.appendRule
		if s.config.MaxDemos > 0 && s.rng.Intn(2) == 0 {
			strategy = s.appendDemo
		}
		if _, err := strategy(ctx, program, bucket, p10, p90); err != nil {
			s.logger.Debug(ctx, "SIMBA strategy failed: %v", err)
			continue
		}
		candidates = append(candidates, program)
		if len(candidates) == s.config.NumCandidates+1 {
			break
		}
	}
	return candidates, ctx.Err()
}

// dropDemos removes max(Poisson(n/d), [n >= d]) demo positions, drawn with
// replacement, from every predictor, where n is the most demos any predictor
// holds and d is MaxDemos, or 3 when MaxDemos is 0.
func (s *SIMBA) dropDemos(program core.Program) {
	predictors := instructionTargets(program)
	most := 0
	for _, predictor := range predictors {
		most = max(most, len(predictor.GetDemos()))
	}
	limit := s.config.MaxDemos
	if limit <= 0 {
		limit = 3
	}
	count := simbaPoisson(s.rng, float64(most)/float64(limit))
	if most >= limit {
		count = max(count, 1)
	}
	drop := map[int]bool{}
	for range min(count, most) {
		drop[s.rng.Intn(most)] = true
	}
	if len(drop) == 0 {
		return
	}
	for _, predictor := range predictors {
		var kept []core.Example
		for i, demo := range predictor.GetDemos() {
			if !drop[i] {
				kept = append(kept, demo)
			}
		}
		predictor.SetDemos(kept)
	}
}

// simbaPoisson draws from a Poisson distribution with mean lambda (Knuth).
func simbaPoisson(rng *rand.Rand, lambda float64) int {
	limit, product, count := math.Exp(-lambda), rng.Float64(), 0
	for product > limit {
		product *= rng.Float64()
		count++
	}
	return count
}

// simbaDemoFieldMaxLen is DSPy's default demo_input_field_maxlen.
const simbaDemoFieldMaxLen = 100_000

// appendDemo gives every predictor its last call in the bucket's best run as
// a demo, unless that run scored at or below the batch's 10th percentile.
func (s *SIMBA) appendDemo(_ context.Context, program core.Program, bucket simbaBucket, p10, _ float64) (bool, error) {
	good := bucket.runs[0]
	if !(good.score > p10) {
		return false, nil
	}
	last := map[string]simbaCall{}
	for _, call := range good.trace {
		last[call.name] = call
	}
	for name, predictor := range namedPredictors(program) {
		call, ok := last[name]
		if !ok {
			continue
		}
		inputs := maps.Clone(call.inputs)
		for k, v := range inputs {
			if text := fmt.Sprint(v); len(text) > simbaDemoFieldMaxLen && utf8.RuneCountInString(text) > simbaDemoFieldMaxLen {
				inputs[k] = fmt.Sprintf("%.*s\n\t\t... <TRUNCATED FOR BREVITY>", simbaDemoFieldMaxLen, text)
			}
		}
		predictor.SetDemos(append(slices.Clone(predictor.GetDemos()), core.Example{Inputs: inputs, Outputs: maps.Clone(call.outputs)}))
	}
	return true, nil
}

// appendRule asks the prompt model once to contrast the bucket's best and
// worst runs, and appends its advice to each predictor it names. It declines
// when the best run is at or below the batch's 10th percentile or the worst
// is at or above its 90th.
func (s *SIMBA) appendRule(ctx context.Context, program core.Program, bucket simbaBucket, p10, p90 float64) (bool, error) {
	good, bad := bucket.runs[0], bucket.runs[len(bucket.runs)-1]
	if !(good.score > p10) || !(bad.score < p90) {
		return false, nil
	}
	better, worse := simbaTrajectory(good), simbaTrajectory(bad)
	if good.score <= bad.score {
		// With no contrast, show only one side, as DSPy does.
		if good.score > p90 {
			worse = simbaTrajectory(simbaRun{})
		} else {
			better = simbaTrajectory(simbaRun{})
		}
	}
	if s.promptModel == nil {
		return false, fmt.Errorf("SIMBA has no prompt model for feedback")
	}
	targets := instructionTargets(program)
	var definitions strings.Builder
	names := make([]string, len(targets))
	for i, target := range targets {
		names[i] = target.name
		signature := target.GetSignature()
		var inputs, outputs []string
		for _, field := range signature.Inputs {
			inputs = append(inputs, field.Name)
		}
		for _, field := range signature.Outputs {
			outputs = append(outputs, field.Name)
		}
		fmt.Fprintf(&definitions, "Module %s\n\tInput Fields: %s\n\tOutput Fields: %s\n\tOriginal Instructions: %s\n",
			target.name, strings.Join(inputs, ", "), strings.Join(outputs, ", "), signature.Instruction)
	}
	prompt := simbaFeedbackPrompt + "\n\n" + simbaPromptFields(map[string]any{
		"modules_defn":              definitions.String(),
		"program_inputs":            good.example.Inputs,
		"oracle_metadata":           good.example.Outputs,
		"better_program_trajectory": better["trajectory"],
		"better_program_outputs":    better["outputs"],
		"better_reward_value":       better["reward"],
		"worse_program_trajectory":  worse["trajectory"],
		"worse_program_outputs":     worse["outputs"],
		"worse_reward_value":        worse["reward"],
		"module_names":              names,
	})
	core.RecordModelCall(ctx, s.promptModel)
	response, err := s.promptModel.Generate(ctx, prompt)
	if err != nil {
		return false, err
	}
	advice, err := simbaParseAdvice(response.Content)
	if err != nil {
		return false, err
	}
	for _, target := range targets {
		if text, ok := advice[target.name]; ok {
			signature := target.GetSignature()
			target.SetSignature(signature.WithInstruction(signature.Instruction + "\n\n" + text))
		}
	}
	return true, nil
}

// simbaTrajectory renders a run for the feedback prompt; a zero run is DSPy's
// "N/A" side.
func simbaTrajectory(run simbaRun) map[string]any {
	if run.prediction == nil {
		return map[string]any{"trajectory": []any{}, "outputs": map[string]any{"N/A": "Prediction not available"}, "reward": "N/A"}
	}
	trajectory := make([]map[string]any, len(run.trace))
	for i, call := range run.trace {
		trajectory[i] = map[string]any{"module_name": call.name, "inputs": call.inputs, "outputs": call.outputs}
	}
	return map[string]any{"trajectory": trajectory, "outputs": run.prediction, "reward": run.score}
}

const simbaFeedbackPrompt = `You will be given two trajectories of an LLM-driven program's execution. Your goal is to help the program's modules build up experience on how to maximize the reward value assigned to the program's outputs if it were to receive similar inputs in the future.

The module won't see its own history. It will rely on your advice balancing being concrete and being generalizable.

In your advice:
- Avoid boilerplate. Offer advice that would change the module's behavior for the better in the future.
- Ensure that advice offered to a module M is specific to that M's specific sub-task, not the overall program.
- Rely on contrasting the behavior of the worse trajectory against the better trajectory in making recommendations.
- Ensure each unique module name appears exactly once as a key in the advice dictionary.

Reply with one JSON object: {"discussion": "<blame of where each module went wrong, if it did>", "module_advice": {"<module name>": "If the module receives ${description of input or patterns therein}, then it should ${description of content, behavior, or strategies to adopt and/or others to avoid}."}}`

// simbaPromptFields renders each field as JSON, or as text when a value
// cannot be encoded.
func simbaPromptFields(fields map[string]any) string {
	var text strings.Builder
	encoder := json.NewEncoder(&text)
	encoder.SetEscapeHTML(false)
	encoder.SetIndent("", "  ")
	for _, name := range slices.Sorted(maps.Keys(fields)) {
		fmt.Fprintf(&text, "%s:\n", name)
		if value, ok := fields[name].(string); ok {
			fmt.Fprintln(&text, value)
		} else if err := encoder.Encode(fields[name]); err != nil {
			fmt.Fprintln(&text, fields[name])
		}
		text.WriteByte('\n')
	}
	return text.String()
}

func simbaParseAdvice(content string) (map[string]string, error) {
	start, end := strings.Index(content, "{"), strings.LastIndex(content, "}")
	if start < 0 || end < start {
		return nil, fmt.Errorf("feedback has no JSON object: %.200q", content)
	}
	var reply struct {
		ModuleAdvice map[string]any `json:"module_advice"`
	}
	if err := json.Unmarshal([]byte(content[start:end+1]), &reply); err != nil {
		return nil, fmt.Errorf("feedback is not valid JSON: %w", err)
	}
	if reply.ModuleAdvice == nil {
		return nil, fmt.Errorf("feedback has no module_advice: %.200q", content)
	}
	advice := make(map[string]string, len(reply.ModuleAdvice))
	for name, value := range reply.ModuleAdvice {
		if text, ok := value.(string); ok {
			advice[name] = text
		} else {
			advice[name] = fmt.Sprint(value)
		}
	}
	return advice, nil
}

// simbaTraceForward isolates observations per example; parallel examples never
// share a trace buffer. Record only declared fields so provider metadata is not a demo.
func simbaTraceForward(ctx context.Context, program core.Program, inputs map[string]any) (map[string]any, []simbaCall, error) {
	ctx, calls := predtrace.Collect(ctx, predictorNames(instructionTargets(program)))
	prediction, err := program.Forward(ctx, inputs)
	var trace []simbaCall
	for _, call := range calls() {
		if demo, ok := demonstration(call); ok {
			trace = append(trace, simbaCall{name: call.Name, inputs: demo.Inputs, outputs: demo.Outputs})
		}
	}
	return prediction, trace, err
}
