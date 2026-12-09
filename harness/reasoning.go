package harness

import (
	"fmt"
	"strings"
)

// The reasoning quality gate (optuneutils.trajectory_generation.reasoning_validation).

func reasoningOK(reasoning string, rules ReasoningEnforcement) bool {
	text := pyStrip(reasoning)
	if pyLen(text) < rules.MinChars {
		return false
	}
	low := strings.ToLower(text)
	found := 0
	for _, marker := range rules.TemplateMarkers {
		if strings.Contains(low, marker) {
			found++
		}
	}
	return found >= rules.MinMarkers
}

func reasoningRejectNudge(reasoning string) string {
	seen := pyStrip(reasoning)
	seenNote := "Your reasoning field was empty."
	if seen != "" {
		seenNote = fmt.Sprintf(`Your reasoning was too short or off-template (got: "%s...").`, pySlice(seen, 0, 120))
	}
	return seenNote + " Do NOT accept this final_answer. Re-emit final_answer and " +
		"generate `reasoning` FIRST, before `answer`, following this exact template: " +
		"'Returning to the question: <restate>. Constraints: <each qualifier>. " +
		"I found: <the observed values per constraint>. Therefore: <why the answer " +
		"satisfies every constraint>.' Cite only values you already saw in a prior " +
		"tool_response, then repeat the same `answer`. Keep reasoning under ~150 words."
}
