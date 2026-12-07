package harness

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"strings"
	"time"
)

const maxErrorBody = 500

// HTTPToolsOptions configures HTTPTools.
type HTTPToolsOptions struct {
	// Headers sent with every call, e.g. an API key.
	Headers map[string]string
	// Tools limits the API to these contract tools. Empty means every contract
	// tool no other tool or provider implements.
	Tools []string
	// Timeout of one call (default 30s).
	Timeout time.Duration
	// HTTPClient overrides the client used for calls.
	HTTPClient *http.Client
}

// HTTPToolSet serves contract tools from a REST API: POST {baseURL}/{tool_name}
// with the arguments as the JSON body, as the platform calls API tool sources
// during agentic evaluation. The tool schemas come from the contract.
type HTTPToolSet struct {
	baseURL string
	opts    HTTPToolsOptions
}

// HTTPTools serves contract tools from the REST API at baseURL.
func HTTPTools(baseURL string, opts HTTPToolsOptions) *HTTPToolSet {
	if opts.Timeout == 0 {
		opts.Timeout = 30 * time.Second
	}
	if opts.HTTPClient == nil {
		opts.HTTPClient = &http.Client{}
	}
	return &HTTPToolSet{baseURL: strings.TrimRight(baseURL, "/"), opts: opts}
}

// Tools implements ToolProvider; a catch-all set returns none here and serves
// the remaining contract tools instead.
func (s *HTTPToolSet) Tools(ctx context.Context, contractToolNames []string) ([]Tool, error) {
	tools := make([]Tool, len(s.opts.Tools))
	for i, name := range s.opts.Tools {
		tools[i] = s.Tool(name)
	}
	return tools, nil
}

func (s *HTTPToolSet) isCatchAll() bool { return len(s.opts.Tools) == 0 }

// Tool is the API's tool called name.
func (s *HTTPToolSet) Tool(name string) Tool { return &httpTool{set: s, name: name} }

func (s *HTTPToolSet) call(ctx context.Context, name string, arguments json.RawMessage) string {
	ctx, cancel := context.WithTimeout(ctx, s.opts.Timeout)
	defer cancel()
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, s.baseURL+"/"+name, bytes.NewReader(arguments))
	if err != nil {
		return fmt.Sprintf("ERROR: REST tool dispatch failed: %v", err)
	}
	req.Header.Set("Content-Type", "application/json")
	for k, v := range s.opts.Headers {
		req.Header.Set(k, v)
	}
	resp, err := s.opts.HTTPClient.Do(req)
	if err != nil {
		return fmt.Sprintf("ERROR: REST tool dispatch failed: %v", err)
	}
	defer resp.Body.Close()
	body, err := io.ReadAll(resp.Body)
	if err != nil {
		return fmt.Sprintf("ERROR: REST tool dispatch failed: %v", err)
	}
	if resp.StatusCode < 200 || resp.StatusCode >= 400 {
		return fmt.Sprintf("ERROR: REST tool dispatch failed: HTTP %d: %s", resp.StatusCode, pySlice(string(body), 0, maxErrorBody))
	}
	return string(body)
}

type httpTool struct {
	set  *HTTPToolSet
	name string
}

func (t *httpTool) Name() string                { return t.name }
func (t *httpTool) Description() string         { return "" }
func (t *httpTool) Parameters() json.RawMessage { return nil }
func (t *httpTool) Call(ctx context.Context, arguments json.RawMessage) (string, error) {
	return t.set.call(ctx, t.name, arguments), nil
}
