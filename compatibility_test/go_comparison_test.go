package main

import "testing"

// The comparison must run SIMBA with the settings it reports and the Python
// side uses.
func TestComparisonSIMBARunsRequestedSettings(t *testing.T) {
	config := newComparisonSIMBA(4, 6).GetConfig()
	if config.BatchSize != 4 || config.MaxSteps != 6 || config.NumCandidates != 4 || config.SamplingTemperature != 0.2 {
		t.Fatalf("got batch %d, steps %d, candidates %d, temperature %v; want 4, 6, 4, 0.2",
			config.BatchSize, config.MaxSteps, config.NumCandidates, config.SamplingTemperature)
	}
}
