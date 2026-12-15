package optimizers

import (
	"strings"
	"time"

	"github.com/XiaoConstantine/dspy-go/pkg/core"
)

// CurrentPopulation returns the latest GEPA population.
func (g *GEPA) CurrentPopulation() *Population {
	return g.getCurrentPopulation()
}

// HasConverged returns whether GEPA's convergence criteria have been met.
func (g *GEPA) HasConverged() bool {
	return g.hasConverged()
}

func (g *GEPA) candidateFromSeed(seed *GEPACandidate, instruction string, generation int, parentIDs []string, extraMetadata map[string]any) *GEPACandidate {
	moduleName := seedModuleName(seed)

	return &GEPACandidate{
		ID:             g.generateCandidateID(),
		ModuleName:     moduleName,
		Instruction:    instruction,
		ComponentTexts: deriveCandidateComponentTexts(seed, moduleName, instruction),
		Generation:     generation,
		ParentIDs:      append([]string(nil), parentIDs...),
		CreatedAt:      time.Now(),
		Metadata:       mergeCandidateMetadata(extraMetadata, seed.Metadata),
	}
}

// metricsFor requires the state write lock.
func (s *GEPAState) metricsFor(id string) *CandidateMetrics {
	if s.CandidateMetrics[id] == nil {
		s.CandidateMetrics[id] = &CandidateMetrics{}
	}
	return s.CandidateMetrics[id]
}

func (s *GEPAState) recordCandidateFitness(candidate *GEPACandidate) {
	s.mu.Lock()
	defer s.mu.Unlock()

	metrics := s.metricsFor(candidate.ID)
	metrics.AverageFitness = candidate.Fitness
	metrics.BestFitness = max(metrics.BestFitness, candidate.Fitness)
}

// CloneCandidate returns a deep copy of the candidate so callers can evaluate
// or mutate it without affecting the original lineage record.
func CloneCandidate(candidate *GEPACandidate) *GEPACandidate {
	if candidate == nil {
		return nil
	}

	cloned := &GEPACandidate{
		ID:             candidate.ID,
		ModuleName:     candidate.ModuleName,
		Instruction:    candidate.Instruction,
		ComponentTexts: cloneComponentTexts(candidate.ComponentTexts),
		Generation:     candidate.Generation,
		Fitness:        candidate.Fitness,
		CreatedAt:      candidate.CreatedAt,
	}

	if len(candidate.ParentIDs) > 0 {
		cloned.ParentIDs = append([]string(nil), candidate.ParentIDs...)
	}
	if len(candidate.Demonstrations) > 0 {
		cloned.Demonstrations = append([]core.Example(nil), candidate.Demonstrations...)
	}
	cloned.Metadata = cloneCandidateMetadata(candidate.Metadata)

	return cloned
}

func seedModuleName(seed *GEPACandidate) string {
	if seed != nil && strings.TrimSpace(seed.ModuleName) != "" {
		return seed.ModuleName
	}
	return "agent_artifact"
}

func cloneCandidateMetadata(source map[string]any) map[string]any {
	cloned := make(map[string]any, len(source))
	for key, value := range source {
		cloned[key] = value
	}
	return cloned
}

func mergeCandidateMetadata(extra map[string]any, sources ...map[string]any) map[string]any {
	merged := make(map[string]any)
	// Earlier sources win for conflicting inherited keys; the explicit extra
	// metadata for the new candidate overwrites inherited values last.
	for _, source := range sources {
		for key, value := range source {
			if _, exists := merged[key]; !exists {
				merged[key] = value
			}
		}
	}
	for key, value := range extra {
		merged[key] = value
	}
	return merged
}
