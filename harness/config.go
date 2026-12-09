package harness

import "encoding/json"

// Constants shared with the platform's agentic evaluation loop
// (optuneutils.trajectory_generation.config). The model was trained and
// evaluated against these exact strings.

// FinalAnswerToolName is the harness's built-in tool the model calls to answer.
const FinalAnswerToolName = "final_answer"

// finalAnswerTool keeps the platform's key order: chat templates render tools verbatim.
var finalAnswerTool = json.RawMessage(`{"type": "function", "function": {"name": "final_answer", ` +
	`"description": "Submit the final answer. Call this only after you have observed the answer value in a prior tool response.", ` +
	`"parameters": {"type": "object", "properties": {"reasoning": {"type": "string", ` +
	`"description": "Generate this FIRST, before the answer. Follow the template: 'Returning to the question: ... Constraints: ... I found: ... Therefore: ...' citing only values observed in prior tool outputs. Keep it under ~150 words."}, ` +
	`"answer": {"type": "string", "description": "The exact answer, copied verbatim from a prior tool response."}}, ` +
	`"required": ["reasoning", "answer"]}}}`)

// noThinkingExtraBody keeps thinking off, as in the platform's evaluation calls.
func noThinkingExtraBody() map[string]any {
	return map[string]any{"chat_template_kwargs": map[string]any{"enable_thinking": false}}
}

const (
	mustCallToolTextNudge  = "You must call a tool at least once successfully before providing a final answer. Use the tool schemas provided."
	mustCallToolFinalNudge = "You must call a tool at least once successfully before submitting a final answer."
	// A model that insists, as one decoding greedily does, gets its next final_answer accepted.
	maxMustCallToolRejections = 3
	endOfBudgetCoda           = "You have used your tool-call budget. " +
		"Based ONLY on values you have actually observed in the tool " +
		"outputs above, call final_answer now. Generate `reasoning` " +
		"FIRST (non-empty), then `answer`."
)

func duplicateCallNudge(toolName string) string {
	return "You have already called " + toolName + " with identical arguments successfully. " +
		"CHANGE your approach or call final_answer NOW."
}

func repeatedFailureNudge(toolName string) string {
	return "Tool " + toolName + " has failed repeatedly with these arguments. CHANGE your approach or call final_answer NOW."
}
