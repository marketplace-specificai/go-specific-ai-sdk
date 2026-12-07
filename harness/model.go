package harness

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"strings"
	"sync"
	"time"
)

// Message is one OpenAI chat message in the conversation history.
type Message struct {
	Role       string            `json:"role"`
	Content    string            `json:"content"`
	ToolCalls  []MessageToolCall `json:"tool_calls,omitempty"`
	ToolCallID string            `json:"tool_call_id,omitempty"`
}

// MessageToolCall is an OpenAI tool_calls entry.
type MessageToolCall struct {
	ID       string          `json:"id"`
	Type     string          `json:"type"`
	Function MessageFunction `json:"function"`
}

// MessageFunction is the function part of a tool_calls entry; Arguments is a JSON string.
type MessageFunction struct {
	Name      string `json:"name"`
	Arguments string `json:"arguments"`
}

// ChatReply is one assistant message: its text and the tool calls it requested.
type ChatReply struct {
	Content   string
	ToolCalls []ToolCall
}

// ChatModel is what the harness needs from a model. Implement it to run the
// harness on a backend that is not OpenAI compatible.
type ChatModel interface {
	// Chat returns the next assistant message for messages, offering tools
	// (OpenAI function definitions).
	Chat(ctx context.Context, messages []Message, tools []json.RawMessage, maxTokens int) (*ChatReply, error)
}

// OpenAIModel is an OpenAI-compatible /chat/completions endpoint: the platform
// gateway, vLLM, or any compatible server.
//
// When the server returns no tool_calls but the text holds them (a stock vLLM
// without the SpecificAI tool parser), they are parsed here. When the server
// refuses tools outright, the request is repeated with tool_choice "none" and
// parsing stays client side from then on.
type OpenAIModel struct {
	BaseURL   string
	Model     string
	APIKey    string
	Headers   map[string]string
	ExtraBody map[string]any
	Timeout   time.Duration
	// MaxRetries for connection errors, 408, 409, 429 and 5xx (0 means 2; negative disables).
	MaxRetries int
	HTTPClient *http.Client

	mu              sync.Mutex
	clientSideTools bool
	callIDs         int
}

type chatResponse struct {
	Choices []struct {
		Message struct {
			Content   *string `json:"content"`
			ToolCalls []struct {
				ID       string `json:"id"`
				Function struct {
					Name      string          `json:"name"`
					Arguments json.RawMessage `json:"arguments"`
				} `json:"function"`
			} `json:"tool_calls"`
		} `json:"message"`
	} `json:"choices"`
}

type statusError struct {
	status int
	body   string
}

func (e *statusError) Error() string { return fmt.Sprintf("HTTP %d: %s", e.status, e.body) }

// isToolChoiceRejection: a server without a tool parser (stock vllm serve) rejects tool_choice "auto" with a 400.
func isToolChoiceRejection(err error) bool {
	se, ok := err.(*statusError)
	if !ok || se.status != http.StatusBadRequest {
		return false
	}
	text := strings.ToLower(se.body)
	return strings.Contains(text, "tool") &&
		(strings.Contains(text, "auto") || strings.Contains(text, "parser") || strings.Contains(text, "tool_choice"))
}

// Chat implements ChatModel.
func (m *OpenAIModel) Chat(ctx context.Context, messages []Message, tools []json.RawMessage, maxTokens int) (*ChatReply, error) {
	m.mu.Lock()
	clientSide := m.clientSideTools
	m.mu.Unlock()

	resp, err := m.create(ctx, messages, tools, maxTokens, clientSide)
	if err != nil && len(tools) > 0 && !clientSide && isToolChoiceRejection(err) {
		m.mu.Lock()
		m.clientSideTools = true
		m.mu.Unlock()
		resp, err = m.create(ctx, messages, tools, maxTokens, true)
	}
	if err != nil {
		return nil, fmt.Errorf("%w: model request failed: %v", ErrModel, err)
	}
	if len(resp.Choices) == 0 {
		return nil, fmt.Errorf("%w: model returned no choices", ErrModel)
	}
	message := resp.Choices[0].Message
	content := ""
	if message.Content != nil {
		content = *message.Content
	}
	if len(message.ToolCalls) > 0 {
		calls := make([]ToolCall, len(message.ToolCalls))
		for i, tc := range message.ToolCalls {
			id := tc.ID
			if id == "" {
				id = m.nextID()
			}
			calls[i] = ToolCall{ID: id, Name: tc.Function.Name, RawArguments: wireArguments(tc.Function.Arguments)}
		}
		return &ChatReply{Content: content, ToolCalls: calls}, nil
	}
	return m.replyFromText(content, tools), nil
}

// wireArguments is the argument string of a tool call; a server that sends an object gets it serialized.
func wireArguments(raw json.RawMessage) string {
	if len(raw) == 0 || string(raw) == "null" {
		return "{}"
	}
	var s string
	if json.Unmarshal(raw, &s) == nil {
		return s
	}
	if parsed, err := parseJSON(string(raw)); err == nil {
		return rawArguments(parsed)
	}
	return string(raw)
}

func (m *OpenAIModel) replyFromText(content string, tools []json.RawMessage) *ChatReply {
	offered := map[string]bool{}
	for _, raw := range tools {
		if name, err := schemaName(raw); err == nil {
			offered[name] = true
		}
	}
	parsed, leading := parseTextToolCalls(content, offered)
	if len(parsed) == 0 {
		return &ChatReply{Content: content}
	}
	calls := make([]ToolCall, len(parsed))
	for i, call := range parsed {
		calls[i] = ToolCall{ID: m.nextID(), Name: call.name, RawArguments: rawArguments(call.arguments)}
	}
	return &ChatReply{Content: leading, ToolCalls: calls}
}

func (m *OpenAIModel) nextID() string {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.callIDs++
	return fmt.Sprintf("call_%d", m.callIDs)
}

func (m *OpenAIModel) create(ctx context.Context, messages []Message, tools []json.RawMessage, maxTokens int, clientSide bool) (*chatResponse, error) {
	body := map[string]any{}
	for k, v := range m.ExtraBody {
		body[k] = v
	}
	body["model"] = m.Model
	body["messages"] = messages
	body["max_tokens"] = maxTokens
	if len(tools) > 0 {
		body["tools"] = tools
		if clientSide {
			body["tool_choice"] = "none"
		}
	}
	payload, err := json.Marshal(body)
	if err != nil {
		return nil, err
	}

	retries := m.MaxRetries
	switch {
	case retries == 0:
		retries = 2
	case retries < 0:
		retries = 0
	}
	var lastErr error
	for attempt := 0; attempt <= retries; attempt++ {
		if attempt > 0 {
			select {
			case <-ctx.Done():
				return nil, ctx.Err()
			case <-time.After(time.Duration(500<<(attempt-1)) * time.Millisecond):
			}
		}
		resp, err := m.post(ctx, payload)
		if err == nil {
			return resp, nil
		}
		lastErr = err
		if se, ok := err.(*statusError); ok && !retryable(se.status) {
			return nil, err
		}
		if ctx.Err() != nil {
			return nil, err
		}
	}
	return nil, lastErr
}

func retryable(status int) bool {
	return status == 408 || status == 409 || status == 429 || status >= 500
}

func (m *OpenAIModel) post(ctx context.Context, payload []byte) (*chatResponse, error) {
	timeout := m.Timeout
	if timeout == 0 {
		timeout = 120 * time.Second
	}
	ctx, cancel := context.WithTimeout(ctx, timeout)
	defer cancel()
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, strings.TrimRight(m.BaseURL, "/")+"/chat/completions", bytes.NewReader(payload))
	if err != nil {
		return nil, err
	}
	req.Header.Set("Content-Type", "application/json")
	apiKey := m.APIKey
	if apiKey == "" {
		apiKey = "not-needed"
	}
	req.Header.Set("Authorization", "Bearer "+apiKey)
	for k, v := range m.Headers {
		req.Header.Set(k, v)
	}
	client := m.HTTPClient
	if client == nil {
		client = http.DefaultClient
	}
	resp, err := client.Do(req)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()
	data, err := io.ReadAll(resp.Body)
	if err != nil {
		return nil, err
	}
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		return nil, &statusError{status: resp.StatusCode, body: string(data)}
	}
	var out chatResponse
	if err := json.Unmarshal(data, &out); err != nil {
		return nil, fmt.Errorf("invalid chat completion response: %v", err)
	}
	return &out, nil
}
