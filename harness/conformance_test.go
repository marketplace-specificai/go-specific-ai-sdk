package harness

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"reflect"
	"slices"
	"testing"
)

// The shared scenarios in contracts/harness-conformance, recorded by the Python
// SDK and checked against the platform loop. Absent in the published module.
var fixturesDir = filepath.Join("..", "..", "contracts", "harness-conformance")

type scenarioReply struct {
	Content   string `json:"content"`
	ToolCalls []struct {
		ID        string `json:"id"`
		Name      string `json:"name"`
		Arguments string `json:"arguments"`
	} `json:"tool_calls"`
}

type scenario struct {
	Contract    json.RawMessage     `json:"contract"`
	ToolOutputs map[string][]string `json:"tool_outputs"`
	Sends       []struct {
		User           string            `json:"user"`
		ModelReplies   []scenarioReply   `json:"model_replies"`
		ExpectedEvents []json.RawMessage `json:"expected_events"`
	} `json:"sends"`
	ExpectedMessages json.RawMessage `json:"expected_messages"`
}

type scriptedModel struct{ replies []scenarioReply }

func (m *scriptedModel) Chat(ctx context.Context, messages []Message, tools []json.RawMessage, maxTokens int) (*ChatReply, error) {
	if len(m.replies) == 0 {
		return nil, fmt.Errorf("the scenario ran out of scripted model replies")
	}
	reply := m.replies[0]
	m.replies = m.replies[1:]
	out := &ChatReply{Content: reply.Content}
	for _, c := range reply.ToolCalls {
		out.ToolCalls = append(out.ToolCalls, ToolCall{ID: c.ID, Name: c.Name, RawArguments: c.Arguments})
	}
	return out, nil
}

func scriptedTool(name string, outputs []string) Tool {
	return NewTool(name, "", nil, func(ctx context.Context, args map[string]any) (any, error) {
		if len(outputs) == 0 {
			return nil, fmt.Errorf("the scenario ran out of scripted outputs for %s", name)
		}
		out := outputs[0]
		outputs = outputs[1:]
		return out, nil
	})
}

func jsonEqual(t *testing.T, label string, got any, want json.RawMessage) {
	t.Helper()
	gotData, err := json.Marshal(got)
	if err != nil {
		t.Fatal(err)
	}
	var g, w any
	_ = json.Unmarshal(gotData, &g)
	_ = json.Unmarshal(want, &w)
	if !reflect.DeepEqual(g, w) {
		t.Errorf("%s differs\n got: %s\nwant: %s", label, gotData, want)
	}
}

func TestConformanceScenarios(t *testing.T) {
	paths, _ := filepath.Glob(filepath.Join(fixturesDir, "scenarios", "*.json"))
	if len(paths) == 0 {
		t.Skip("conformance fixtures not found (published module)")
	}
	for _, path := range paths {
		t.Run(filepath.Base(path), func(t *testing.T) {
			data, err := os.ReadFile(path)
			if err != nil {
				t.Fatal(err)
			}
			var sc scenario
			if err := json.Unmarshal(data, &sc); err != nil {
				t.Fatal(err)
			}
			contract, err := ParseContract(sc.Contract)
			if err != nil {
				t.Fatal(err)
			}
			var tools []Tool
			for _, name := range contract.ToolNames() {
				tools = append(tools, scriptedTool(name, sc.ToolOutputs[name]))
			}
			model := &scriptedModel{}
			h, err := NewWithModel(context.Background(), model, contract, WithTools(tools...),
				WithEnforceReasoning(contract.EnforceReasoning), WithSimplification(contract.EnableSimplification))
			if err != nil {
				t.Fatal(err)
			}
			conv := h.Conversation()
			for i, send := range sc.Sends {
				model.replies = send.ModelReplies
				var events []Event
				for event, err := range conv.Send(context.Background(), send.User) {
					if err != nil {
						t.Fatal(err)
					}
					events = append(events, event)
				}
				if len(model.replies) != 0 {
					t.Errorf("send %d: %d scripted replies left over", i, len(model.replies))
				}
				if len(events) != len(send.ExpectedEvents) {
					jsonEqual(t, fmt.Sprintf("send %d events", i), events, mustJSON(send.ExpectedEvents))
					continue
				}
				for j, event := range events {
					jsonEqual(t, fmt.Sprintf("send %d event %d", i, j), event, send.ExpectedEvents[j])
				}
			}
			jsonEqual(t, "messages", conv.Messages(), sc.ExpectedMessages)
		})
	}
}

func mustJSON(v any) json.RawMessage {
	data, _ := json.Marshal(v)
	return data
}

func TestConformanceTextToolCalls(t *testing.T) {
	data, err := os.ReadFile(filepath.Join(fixturesDir, "text_tool_calls.json"))
	if err != nil {
		t.Skip("conformance fixtures not found (published module)")
	}
	var file struct {
		Cases []struct {
			Name     string          `json:"name"`
			Content  string          `json:"content"`
			Offered  []string        `json:"offered"`
			Calls    json.RawMessage `json:"calls"`
			Leftover string          `json:"leftover"`
		} `json:"cases"`
	}
	if err := json.Unmarshal(data, &file); err != nil {
		t.Fatal(err)
	}
	for _, c := range file.Cases {
		offered := map[string]bool{}
		for _, name := range c.Offered {
			offered[name] = true
		}
		calls, leftover := parseTextToolCalls(c.Content, offered)
		got := []map[string]any{}
		for _, call := range calls {
			got = append(got, map[string]any{"name": call.name, "arguments": toPlain(parseArguments(call.arguments))})
		}
		jsonEqual(t, c.Name+" calls", got, c.Calls)
		if leftover != c.Leftover {
			t.Errorf("%s leftover = %q, want %q", c.Name, leftover, c.Leftover)
		}
	}
}

func TestConformanceSystemPromptFields(t *testing.T) {
	data, err := os.ReadFile(filepath.Join(fixturesDir, "system_prompt_fields.json"))
	if err != nil {
		t.Skip("conformance fixtures not found (published module)")
	}
	var file struct {
		Cases []struct {
			Name     string            `json:"name"`
			Template string            `json:"template"`
			Example  string            `json:"example"`
			Fields   map[string]string `json:"fields"`
			Rendered string            `json:"rendered"`
			Unfilled []string          `json:"unfilled"`
		} `json:"cases"`
	}
	if err := json.Unmarshal(data, &file); err != nil {
		t.Fatal(err)
	}
	for _, c := range file.Cases {
		rendered := renderSystemPrompt(c.Template, c.Example, c.Fields)
		if rendered != c.Rendered {
			t.Errorf("%s rendered = %q, want %q", c.Name, rendered, c.Rendered)
		}
		if got := unfilledFields(rendered); !slices.Equal(got, c.Unfilled) {
			t.Errorf("%s unfilled = %q, want %q", c.Name, got, c.Unfilled)
		}
	}
}
