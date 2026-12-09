package harness

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"

	"github.com/modelcontextprotocol/go-sdk/mcp"
)

const goodReasoning = "Returning to the question: a restaurant in the north. Constraints: area north. " +
	"I found: Golden Wok is in the north. Therefore: Golden Wok answers the question."

const contractJSON = `{"system_prompt": "You are a restaurant agent.", "max_turns": 5, "tool_schemas": [
 {"type": "function", "function": {"name": "search_restaurant", "description": "Search.",
  "parameters": {"type": "object", "properties": {"area": {"type": "string", "enum": ["north", "south"]}}, "required": ["area"]}}}]}`

type searchArgs struct {
	Area string `json:"area" jsonschema:"Part of town"`
}

var search = Func("search_restaurant", "Find restaurants.", func(ctx context.Context, args searchArgs) (any, error) {
	return "Golden Wok (" + args.Area + ")", nil
})

func quietLogger() *slog.Logger { return slog.New(slog.NewTextHandler(io.Discard, nil)) }

type recorded struct {
	Method, Path, Query string
	Header              http.Header
	Body                map[string]any
}

// fakeServer routes "METHOD /path" to handlers and records every request.
type fakeServer struct {
	*httptest.Server
	mu       sync.Mutex
	requests []recorded
	routes   map[string]func(body map[string]any) (int, any)
}

func newFakeServer(t *testing.T) *fakeServer {
	s := &fakeServer{routes: map[string]func(map[string]any) (int, any){}}
	s.Server = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var body map[string]any
		_ = json.NewDecoder(r.Body).Decode(&body)
		s.mu.Lock()
		s.requests = append(s.requests, recorded{r.Method, r.URL.Path, r.URL.RawQuery, r.Header.Clone(), body})
		handler := s.routes[r.Method+" "+r.URL.Path]
		s.mu.Unlock()
		status, out := 404, any(map[string]any{"detail": "not found"})
		if handler != nil {
			status, out = handler(body)
		}
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(status)
		if text, ok := out.(string); ok {
			_, _ = w.Write([]byte(text))
			return
		}
		_ = json.NewEncoder(w).Encode(out)
	}))
	t.Cleanup(s.Close)
	return s
}

func (s *fakeServer) route(key string, h func(map[string]any) (int, any)) { s.routes[key] = h }

func (s *fakeServer) find(path string) *recorded {
	s.mu.Lock()
	defer s.mu.Unlock()
	for i := range s.requests {
		if s.requests[i].Path == path {
			return &s.requests[i]
		}
	}
	return nil
}

func completion(content string, calls ...map[string]any) map[string]any {
	message := map[string]any{"role": "assistant", "content": content}
	if len(calls) > 0 {
		var toolCalls []map[string]any
		for _, c := range calls {
			args, _ := json.Marshal(c["arguments"])
			toolCalls = append(toolCalls, map[string]any{"id": c["id"], "type": "function",
				"function": map[string]any{"name": c["name"], "arguments": string(args)}})
		}
		message["tool_calls"] = toolCalls
	}
	return map[string]any{"choices": []any{map[string]any{"index": 0, "message": message}}}
}

func call(id, name string, args map[string]any) map[string]any {
	return map[string]any{"id": id, "name": name, "arguments": args}
}

func replies(items ...any) func(map[string]any) (int, any) {
	var mu sync.Mutex
	return func(map[string]any) (int, any) {
		mu.Lock()
		defer mu.Unlock()
		item := items[0]
		items = items[1:]
		if pair, ok := item.([2]any); ok {
			return pair[0].(int), pair[1]
		}
		return 200, item
	}
}

// platformRoutes serves task "tid" named "restaurant-agent", deployed as version 2.
func platformRoutes(s *fakeServer, chat func(map[string]any) (int, any)) string {
	modelPath := "/ws/models/tid.v2/v1/chat/completions"
	s.route("POST /llm_usecases", func(map[string]any) (int, any) {
		return 200, []any{map[string]any{"group_name": "food", "sub_groups": []any{
			map[string]any{"usecases": []any{map[string]any{"_id": "tid", "usecase_name": "restaurant-agent"}}}}}}
	})
	s.route("GET /public/inference-endpoint/tid", func(map[string]any) (int, any) {
		return 200, map[string]any{"model_id": "tid.v2", "model_url": s.URL + modelPath}
	})
	s.route("GET /public/harness-contract/tid", func(map[string]any) (int, any) { return 200, json.RawMessage(contractJSON) })
	if chat != nil {
		s.route("POST "+modelPath, chat)
	}
	return modelPath
}

func TestPlatformMode(t *testing.T) {
	s := newFakeServer(t)
	modelPath := platformRoutes(s, replies(
		completion("", call("c1", "search_restaurant", map[string]any{"area": "north"})),
		completion("", call("c2", "final_answer", map[string]any{"reasoning": goodReasoning, "answer": "Golden Wok"})),
	))
	ctx := context.Background()
	h, err := New(ctx, WithTaskName("restaurant-agent"), WithTools(search), WithAPIKey("sk-1"), WithBaseURL(s.URL))
	if err != nil {
		t.Fatal(err)
	}
	var outputs []string
	var final *FinalAnswer
	for event, err := range h.Run(ctx, "A restaurant in the north?") {
		if err != nil {
			t.Fatal(err)
		}
		switch e := event.(type) {
		case *ToolResult:
			outputs = append(outputs, e.Output)
		case *FinalAnswer:
			final = e
		}
	}
	if final == nil || final.Answer != "Golden Wok" || final.Reason != StopFinalAnswer {
		t.Fatalf("final = %+v", final)
	}
	if len(outputs) != 1 || outputs[0] != "Golden Wok (north)" {
		t.Errorf("outputs = %v", outputs)
	}
	if q := s.find("/public/harness-contract/tid").Query; q != "version=2" {
		t.Errorf("contract query = %q", q)
	}
	chat := s.find(modelPath)
	if chat.Header.Get("Authorization") != "Bearer sk-1" || chat.Body["model"] != "tid.v2" {
		t.Errorf("chat request = %+v", chat)
	}
	if fmt.Sprint(chat.Body["chat_template_kwargs"]) != "map[enable_thinking:false]" {
		t.Errorf("extra body = %v", chat.Body["chat_template_kwargs"])
	}
	tools := chat.Body["tools"].([]any)
	if len(tools) != 2 || tools[1].(map[string]any)["function"].(map[string]any)["name"] != "final_answer" {
		t.Errorf("tools = %v", tools)
	}
}

func TestPlatformModeErrors(t *testing.T) {
	t.Setenv("SPECIFIC_AI_API_KEY", "")
	t.Setenv("SPECIFIC_AI_BASE_URL", "")
	ctx := context.Background()
	if _, err := New(ctx, WithTaskName("x")); !errors.Is(err, ErrConfig) || !strings.Contains(err.Error(), "WithAPIKey") {
		t.Errorf("missing credentials: %v", err)
	}
	s := newFakeServer(t)
	platformRoutes(s, nil)
	if _, err := New(ctx, WithTaskName("other"), WithAPIKey("k"), WithBaseURL(s.URL)); err == nil || !strings.Contains(err.Error(), `no task named "other"`) {
		t.Errorf("unknown task: %v", err)
	}
	if _, err := New(ctx, WithTaskName("restaurant-agent"), WithAPIKey("k"), WithBaseURL(s.URL)); !errors.Is(err, ErrConfig) || !strings.Contains(err.Error(), "search_restaurant") {
		t.Errorf("missing tool: %v", err)
	}
	fresh := newFakeServer(t)
	platformRoutes(fresh, nil)
	contract, _ := ParseContract([]byte(`{"system_prompt": "p"}`))
	if _, err := New(ctx, WithTaskID("tid"), WithContract(contract), WithAPIKey("k"), WithBaseURL(fresh.URL)); err != nil {
		t.Errorf("explicit contract: %v", err)
	}
	if fresh.find("/public/harness-contract/tid") != nil {
		t.Error("an explicit contract must not be fetched")
	}
}

func TestEndpointModeTextToolCallsAndToolChoiceFallback(t *testing.T) {
	s := newFakeServer(t)
	s.route("POST /v1/chat/completions", replies(
		[2]any{400, map[string]any{"error": map[string]any{"message": `"auto" tool choice requires --enable-auto-tool-choice and --tool-call-parser to be set`}}},
		completion(`{"name": "search_restaurant", "arguments": {"area": "north"}}`),
		completion(`<tool_call>{"name": "final_answer", "arguments": {"reasoning": "`+goodReasoning+`", "answer": "Golden Wok"}}</tool_call>`),
	))
	ctx := context.Background()
	contract, err := ParseContract([]byte(contractJSON))
	if err != nil {
		t.Fatal(err)
	}
	h, err := NewFromEndpoint(ctx, s.URL+"/v1", "restaurant-agent", WithContract(contract), WithTools(search),
		WithExtraBody(nil), WithHeaders(map[string]string{"X-Team": "t"}))
	if err != nil {
		t.Fatal(err)
	}
	final, err := h.Ask(ctx, "A restaurant in the north?")
	if err != nil {
		t.Fatal(err)
	}
	if final.Answer != "Golden Wok" || final.Reason != StopFinalAnswer {
		t.Fatalf("final = %+v", final)
	}
	if len(s.requests) != 3 {
		t.Fatalf("%d requests", len(s.requests))
	}
	if _, ok := s.requests[0].Body["tool_choice"]; ok {
		t.Error("first request must not force tool_choice")
	}
	if s.requests[1].Body["tool_choice"] != "none" || s.requests[2].Body["tool_choice"] != "none" {
		t.Error("tool_choice none after the rejection")
	}
	if _, ok := s.requests[0].Body["chat_template_kwargs"]; ok {
		t.Error("WithExtraBody(nil) must send no extra fields")
	}
	if s.requests[0].Header.Get("X-Team") != "t" {
		t.Error("headers")
	}
	history := s.requests[2].Body["messages"].([]any)
	fn := history[2].(map[string]any)["tool_calls"].([]any)[0].(map[string]any)["function"].(map[string]any)
	if fn["arguments"] != `{"area": "north"}` {
		t.Errorf("arguments in history = %v", fn["arguments"])
	}
}

func TestEndpointModeNeedsContract(t *testing.T) {
	if _, err := NewFromEndpoint(context.Background(), "http://localhost:1/v1", "m"); !errors.Is(err, ErrConfig) {
		t.Errorf("err = %v", err)
	}
}

func TestRegistry(t *testing.T) {
	ctx := context.Background()
	contract, _ := ParseContract([]byte(contractJSON))
	extra := NewTool("extra", "Extra.", nil, func(ctx context.Context, args map[string]any) (any, error) {
		return map[string]any{"ok": true, "n": 2.5}, nil
	})
	reg, err := buildRegistry(ctx, contract, []Tool{search, extra}, nil, quietLogger())
	if err != nil {
		t.Fatal(err)
	}
	if len(reg.schemas) != 2 || string(reg.schemas[0]) != string(contract.ToolSchemas[0]) {
		t.Errorf("schemas = %s", reg.schemas)
	}
	if out, _ := reg.call(ctx, "extra", json.RawMessage(`{}`)); out != `{"n": 2.5, "ok": true}` {
		t.Errorf("extra output = %s", out)
	}
	if out, _ := reg.call(ctx, "nope", json.RawMessage(`{}`)); out != "ERROR: unknown tool 'nope'" {
		t.Errorf("unknown = %s", out)
	}
	if out, _ := reg.call(ctx, "search_restaurant", json.RawMessage(`{}`)); !strings.HasPrefix(out, "ERROR: invalid arguments for search_restaurant") {
		t.Errorf("validation = %s", out)
	}

	bad := map[string]struct {
		tools     []Tool
		providers []ToolProvider
		message   string
	}{
		"missing":   {nil, nil, "search_restaurant"},
		"duplicate": {[]Tool{search, search}, nil, "more than once"},
		"reserved":  {[]Tool{search, NewTool("final_answer", "", nil, nil)}, nil, "final_answer"},
		"catchall":  {nil, []ToolProvider{HTTPTools("http://a", HTTPToolsOptions{}), HTTPTools("http://b", HTTPToolsOptions{})}, "only one HTTPTools"},
	}
	for name, c := range bad {
		if _, err := buildRegistry(ctx, contract, c.tools, c.providers, quietLogger()); !errors.Is(err, ErrConfig) || !strings.Contains(err.Error(), c.message) {
			t.Errorf("%s: %v", name, err)
		}
	}
}

func TestHTTPTools(t *testing.T) {
	s := newFakeServer(t)
	s.route("POST /tools/search_restaurant", func(body map[string]any) (int, any) {
		return 200, map[string]any{"name": "Golden Wok", "area": body["area"]}
	})
	s.route("POST /tools/broken", func(map[string]any) (int, any) { return 500, "kaput" })
	contract, _ := ParseContract([]byte(`{"tool_schemas": [
		{"type": "function", "function": {"name": "search_restaurant"}},
		{"type": "function", "function": {"name": "broken"}}]}`))
	ctx := context.Background()
	reg, err := buildRegistry(ctx, contract, nil, []ToolProvider{HTTPTools(s.URL+"/tools", HTTPToolsOptions{Headers: map[string]string{"X-Key": "k"}})}, quietLogger())
	if err != nil {
		t.Fatal(err)
	}
	out, _ := reg.call(ctx, "search_restaurant", json.RawMessage(`{"area": "north"}`))
	var got map[string]any
	if json.Unmarshal([]byte(out), &got) != nil || got["area"] != "north" {
		t.Errorf("output = %s", out)
	}
	if s.find("/tools/search_restaurant").Header.Get("X-Key") != "k" {
		t.Error("headers")
	}
	if out, _ := reg.call(ctx, "broken", json.RawMessage(`{}`)); out != "ERROR: REST tool dispatch failed: HTTP 500: kaput" {
		t.Errorf("broken = %s", out)
	}
}

func TestConversationHistoryAndReset(t *testing.T) {
	s := newFakeServer(t)
	s.route("POST /v1/chat/completions", replies(
		completion("", call("c1", "search_restaurant", map[string]any{"area": "north"})),
		completion("", call("c2", "final_answer", map[string]any{"reasoning": goodReasoning, "answer": "Golden Wok"})),
		completion("", call("c3", "search_restaurant", map[string]any{"area": "south"})),
		completion("", call("c4", "final_answer", map[string]any{"reasoning": goodReasoning, "answer": "Golden Wok"})),
	))
	ctx := context.Background()
	contract, _ := ParseContract([]byte(contractJSON))
	h, err := NewFromEndpoint(ctx, s.URL+"/v1", "m", WithContract(contract), WithTools(search))
	if err != nil {
		t.Fatal(err)
	}
	conv := h.Conversation()
	for _, msg := range []string{"First?", "And in the south?"} {
		if _, err := conv.Ask(ctx, msg); err != nil {
			t.Fatal(err)
		}
	}
	var roles []string
	for _, m := range s.requests[2].Body["messages"].([]any) {
		roles = append(roles, m.(map[string]any)["role"].(string))
	}
	if strings.Join(roles, ",") != "system,user,assistant,tool,assistant,tool,user" {
		t.Errorf("roles = %v", roles)
	}
	conv.Reset()
	if len(conv.Messages()) != 0 {
		t.Error("reset")
	}
}

// The contract turns both on (teacher generation); evaluating a trained model turns both off.
func TestReasoningGateAndSimplificationOffLikePlatformEvaluation(t *testing.T) {
	s := newFakeServer(t)
	s.route("POST /v1/chat/completions", replies(
		completion("", call("c1", "search_restaurant", map[string]any{"area": "north"})),
		completion("Golden Wok"),
		completion("", call("c2", "search_restaurant", map[string]any{"area": "north"})),
		completion("Golden Wok"),
		completion("", call("c3", "final_answer", map[string]any{"reasoning": goodReasoning, "answer": "x"})),
	))
	ctx := context.Background()
	contract, _ := ParseContract([]byte(contractJSON))
	contract.EnforceReasoning, contract.EnableSimplification = true, true

	h, err := NewFromEndpoint(ctx, s.URL+"/v1", "m", WithContract(contract), WithTools(search))
	if err != nil {
		t.Fatal(err)
	}
	if h.Contract().EnforceReasoning || h.Contract().EnableSimplification || !contract.EnforceReasoning {
		t.Error("the harness turns both off without changing the caller's contract")
	}
	answer, err := h.Ask(ctx, "A restaurant in the north?")
	if err != nil || answer.Answer != "Golden Wok" || answer.Reason != StopText || answer.Turns != 2 {
		t.Fatalf("answer = %+v, %v", answer, err)
	}

	strict, _ := NewFromEndpoint(ctx, s.URL+"/v1", "m", WithContract(contract), WithTools(search), WithEnforceReasoning(true))
	nudged := false
	var last Event
	for event, err := range strict.Run(ctx, "A restaurant in the north?") {
		if err != nil {
			t.Fatal(err)
		}
		if n, ok := event.(*Nudge); ok && strings.Contains(n.Content, "Do NOT accept this final_answer") {
			nudged = true
		}
		last = event
	}
	if final, ok := last.(*FinalAnswer); !nudged || !ok || final.Reason != StopFinalAnswer {
		t.Errorf("nudged = %v, last = %+v", nudged, last)
	}
}

func TestReplaceSystemPrompt(t *testing.T) {
	s := newFakeServer(t)
	lookup := completion("", call("c1", "search_restaurant", map[string]any{"area": "north"}))
	answer := completion("", call("c2", "final_answer", map[string]any{"reasoning": goodReasoning, "answer": "Wok"}))
	s.route("POST /v1/chat/completions", replies(lookup, answer, lookup, answer, lookup, answer, lookup, answer))
	ctx := context.Background()
	contract, _ := ParseContract([]byte(contractJSON))
	contract.InjectedHints = []string{"Areas are lower case."}
	contract.EnrichedPrompt = "Enriched."
	h, err := NewFromEndpoint(ctx, s.URL+"/v1", "m", WithContract(contract), WithTools(search))
	if err != nil {
		t.Fatal(err)
	}
	systemSent := func() string {
		return s.requests[len(s.requests)-1].Body["messages"].([]any)[0].(map[string]any)["content"].(string)
	}
	ask := func(conv *Conversation, msg string) {
		if _, err := conv.Ask(ctx, msg); err != nil {
			t.Fatal(err)
		}
	}

	conv := h.Conversation()
	conv.ReplaceSystemPrompt("You are terse.", true)
	ask(conv, "North?")
	if got := systemSent(); got != "You are terse.\n\n## Tool constraints (auto-generated)\n- Areas are lower case." {
		t.Errorf("with hints = %q", got)
	}
	conv.ReplaceSystemPrompt("You are verbose.", false)
	if got := conv.Messages()[0].Content; got != "You are verbose." {
		t.Errorf("history system message = %q", got)
	}
	ask(conv, "And again?")
	if got := systemSent(); got != "You are verbose." {
		t.Errorf("mid-conversation = %q", got)
	}
	conv.Reset()
	ask(conv, "Fresh?")
	if got := systemSent(); got != "You are verbose." {
		t.Errorf("after reset = %q", got)
	}
	ask(h.Conversation(), "Default?")
	if got := systemSent(); got != "Enriched." {
		t.Errorf("default = %q", got)
	}
}

func TestStoppingEarlyKeepsHistory(t *testing.T) {
	s := newFakeServer(t)
	s.route("POST /v1/chat/completions", replies(completion("", call("c1", "search_restaurant", map[string]any{"area": "north"}))))
	ctx := context.Background()
	contract, _ := ParseContract([]byte(contractJSON))
	h, _ := NewFromEndpoint(ctx, s.URL+"/v1", "m", WithContract(contract), WithTools(search))
	conv := h.Conversation()
	for range conv.Send(ctx, "Hi") {
		break
	}
	if len(conv.Messages()) != 0 {
		t.Error("an abandoned send must not change the history")
	}
}

func TestMCPTools(t *testing.T) {
	server := mcp.NewServer(&mcp.Implementation{Name: "restaurants", Version: "1"}, nil)
	mcp.AddTool(server, &mcp.Tool{Name: "search_restaurant", Description: "Search."},
		func(ctx context.Context, req *mcp.CallToolRequest, args searchArgs) (*mcp.CallToolResult, any, error) {
			return &mcp.CallToolResult{Content: []mcp.Content{&mcp.TextContent{Text: "Golden Wok (" + args.Area + ")"}}}, nil, nil
		})
	mcp.AddTool(server, &mcp.Tool{Name: "extra_tool", Description: "Not in the contract."},
		func(ctx context.Context, req *mcp.CallToolRequest, args struct{}) (*mcp.CallToolResult, any, error) {
			return &mcp.CallToolResult{Content: []mcp.Content{&mcp.TextContent{Text: "extra"}}}, nil, nil
		})
	mcp.AddTool(server, &mcp.Tool{Name: "explode", Description: "Fails."},
		func(ctx context.Context, req *mcp.CallToolRequest, args struct{}) (*mcp.CallToolResult, any, error) {
			return nil, nil, errors.New("kitchen on fire")
		})
	getServer := func(*http.Request) *mcp.Server { return server }
	handlers := map[MCPTransport]http.Handler{
		MCPStreamableHTTP: mcp.NewStreamableHTTPHandler(getServer, nil),
		MCPSSE:            mcp.NewSSEHandler(getServer, nil),
	}
	contract, _ := ParseContract([]byte(contractJSON))
	ctx := context.Background()
	for transport, handler := range handlers {
		t.Run(string(transport), func(t *testing.T) {
			var keys sync.Map
			ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				keys.Store(r.Header.Get("X-Api-Key"), true)
				handler.ServeHTTP(w, r)
			}))
			defer ts.Close()
			provider := MCPTools(ts.URL, MCPToolsOptions{Headers: map[string]string{"X-Api-Key": "secret"}})
			reg, err := buildRegistry(ctx, contract, nil, []ToolProvider{provider}, quietLogger())
			if err != nil {
				t.Fatal(err)
			}
			if string(reg.schemas[0]) != string(contract.ToolSchemas[0]) || len(reg.schemas) != 3 {
				t.Errorf("schemas = %d", len(reg.schemas))
			}
			if out, _ := reg.call(ctx, "search_restaurant", json.RawMessage(`{"area": "north"}`)); out != "Golden Wok (north)" {
				t.Errorf("search_restaurant = %q", out)
			}
			if out, _ := reg.call(ctx, "extra_tool", json.RawMessage(`{}`)); out != "extra" {
				t.Errorf("extra_tool = %q", out)
			}
			if _, ok := keys.Load("secret"); !ok {
				t.Error("headers were not sent")
			}
			if _, ok := keys.Load(""); ok {
				t.Error("a request went without the headers")
			}
			if out, _ := reg.call(ctx, "explode", json.RawMessage(`{}`)); !strings.HasPrefix(out, "ERROR: ") || !strings.Contains(out, "kitchen on fire") {
				t.Errorf("explode = %q", out)
			}
		})
	}
	if _, err := MCPTools("http://127.0.0.1:9/mcp", MCPToolsOptions{}).Tools(ctx, nil); err == nil || !strings.Contains(err.Error(), "could not connect") {
		t.Errorf("unreachable: %v", err)
	}
}

func TestConversationFieldsFillTheSystemPrompt(t *testing.T) {
	s := newFakeServer(t)
	lookup := completion("", call("c1", "search_restaurant", map[string]any{"area": "north"}))
	answer := completion("", call("c2", "final_answer", map[string]any{"reasoning": goodReasoning, "answer": "Wok"}))
	s.route("POST /v1/chat/completions", replies(lookup, answer, lookup, answer, lookup, answer, lookup, answer))
	ctx := context.Background()
	contract, _ := ParseContract([]byte(contractJSON))
	contract.SystemPrompt = "Reviews by {{channel}}. Input: {{example}}"
	var logs strings.Builder
	logger := slog.New(slog.NewTextHandler(&logs, nil))
	h, err := NewFromEndpoint(ctx, s.URL+"/v1", "m", WithContract(contract), WithTools(search), WithLogger(logger))
	if err != nil {
		t.Fatal(err)
	}
	systemSent := func() string {
		return s.requests[len(s.requests)-1].Body["messages"].([]any)[0].(map[string]any)["content"].(string)
	}
	ask := func(conv *Conversation, msg string) {
		if _, err := conv.Ask(ctx, msg); err != nil {
			t.Fatal(err)
		}
	}

	conv := h.Conversation(WithFields(map[string]string{"channel": "email"}))
	ask(conv, "North?")
	ask(conv, "And Thai?")
	if got := systemSent(); got != "Reviews by email. Input: North?" {
		t.Errorf("with fields = %q", got)
	}
	conv.ReplaceSystemPrompt("Via {{channel}} about {{example}}", false)
	if got := conv.Messages()[0].Content; got != "Via email about North?" {
		t.Errorf("replaced = %q", got)
	}
	ask(h.Conversation(WithFields(map[string]string{"channel": "chat", "example": "a review"})), "Ignored?")
	if got := systemSent(); got != "Reviews by chat. Input: a review" {
		t.Errorf("example field = %q", got)
	}
	if logs.Len() != 0 {
		t.Errorf("unexpected warning: %s", logs.String())
	}
	ask(h.Conversation(), "South?")
	if got := systemSent(); got != "Reviews by {{channel}}. Input: South?" {
		t.Errorf("no fields = %q", got)
	}
	if !strings.Contains(logs.String(), "fields with no value: channel.") {
		t.Errorf("warning = %q", logs.String())
	}
}
