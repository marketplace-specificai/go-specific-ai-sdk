package harness

import "encoding/json"

// Event is one step of a conversation turn: *AssistantTurn, *ToolResult,
// *Nudge or *FinalAnswer. Every event marshals to JSON with a "type" field.
type Event interface {
	// Type is "assistant_turn", "tool_result", "harness_nudge" or "final_answer".
	Type() string
}

// ToolCall is one tool call the model requested.
type ToolCall struct {
	ID        string         `json:"id"`
	Name      string         `json:"name"`
	Arguments map[string]any `json:"arguments"`
	// RawArguments is the argument JSON as the model wrote it. A custom ChatModel
	// should set it; Arguments is derived from it.
	RawArguments string `json:"-"`
}

// AssistantTurn: the model answered with text, tool calls, or both.
type AssistantTurn struct {
	Turn      int        `json:"turn"`
	Content   string     `json:"content"`
	ToolCalls []ToolCall `json:"tool_calls"`
}

// ToolResult is what the model was told about one of its tool calls.
type ToolResult struct {
	Turn      int            `json:"turn"`
	CallID    string         `json:"call_id"`
	Name      string         `json:"name"`
	Arguments map[string]any `json:"arguments"`
	// Output is what the model sees, including any recovery hint.
	Output string `json:"output"`
	OK     bool   `json:"ok"`
	// Executed is false when the harness answered without running the tool
	// (a repeated call, or a rejected final_answer).
	Executed bool `json:"executed"`
	// RawOutput is what the tool returned; nil when it did not run.
	RawOutput *string `json:"raw_output"`
}

// Nudge: the harness steered the model with a user message (missing tool call,
// weak reasoning, or the turn budget ran out).
type Nudge struct {
	Turn    int    `json:"turn"`
	Content string `json:"content"`
}

// StopReason says how a turn ended.
type StopReason string

const (
	// StopFinalAnswer: the model called final_answer.
	StopFinalAnswer StopReason = "final_answer"
	// StopText: the model answered in plain text.
	StopText StopReason = "text"
	// StopCoda: the model answered after the turn budget ran out.
	StopCoda StopReason = "coda"
	// StopExhausted: no answer.
	StopExhausted StopReason = "exhausted"
)

// FinalAnswer is always the last event of a Send.
type FinalAnswer struct {
	Answer    string     `json:"answer"`
	Reasoning string     `json:"reasoning"`
	Reason    StopReason `json:"reason"`
	Turns     int        `json:"turns"`
}

func (*AssistantTurn) Type() string { return "assistant_turn" }
func (*ToolResult) Type() string    { return "tool_result" }
func (*Nudge) Type() string         { return "harness_nudge" }
func (*FinalAnswer) Type() string   { return "final_answer" }

func withType(eventType string, v any) ([]byte, error) {
	data, err := json.Marshal(v)
	if err != nil {
		return nil, err
	}
	typeField, _ := json.Marshal(eventType)
	return append([]byte(`{"type":`+string(typeField)+`,`), data[1:]...), nil
}

func (e *AssistantTurn) MarshalJSON() ([]byte, error) {
	type plain AssistantTurn
	p := plain(*e)
	if p.ToolCalls == nil {
		p.ToolCalls = []ToolCall{}
	}
	return withType(e.Type(), p)
}

func (e *ToolResult) MarshalJSON() ([]byte, error) {
	type plain ToolResult
	return withType(e.Type(), plain(*e))
}

func (e *Nudge) MarshalJSON() ([]byte, error) {
	type plain Nudge
	return withType(e.Type(), plain(*e))
}

func (e *FinalAnswer) MarshalJSON() ([]byte, error) {
	type plain FinalAnswer
	return withType(e.Type(), plain(*e))
}
