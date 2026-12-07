package harness

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"strings"
	"time"

	"github.com/modelcontextprotocol/go-sdk/mcp"
)

// MCPTransport selects how to reach an MCP server.
type MCPTransport string

const (
	// MCPAuto tries streamable HTTP, then SSE, as the platform does.
	MCPAuto MCPTransport = ""
	// MCPStreamableHTTP is the streamable HTTP transport.
	MCPStreamableHTTP MCPTransport = "streamable_http"
	// MCPSSE is the older SSE transport.
	MCPSSE MCPTransport = "sse"
)

// MCPToolsOptions configures MCPTools.
type MCPToolsOptions struct {
	// Headers sent with every request, e.g. Authorization.
	Headers map[string]string
	// Include limits the tools to these names; empty means all.
	Include []string
	// Transport defaults to MCPAuto.
	Transport MCPTransport
	// Timeout of one request (default 30s).
	Timeout time.Duration
}

// MCPToolSet serves the tools an MCP server lists.
type MCPToolSet struct {
	url  string
	opts MCPToolsOptions
}

// MCPTools serves the tools of the MCP server at url.
func MCPTools(url string, opts MCPToolsOptions) *MCPToolSet {
	if opts.Timeout == 0 {
		opts.Timeout = 30 * time.Second
	}
	return &MCPToolSet{url: url, opts: opts}
}

// Tools implements ToolProvider.
func (s *MCPToolSet) Tools(ctx context.Context, contractToolNames []string) ([]Tool, error) {
	include := map[string]bool{}
	for _, name := range s.opts.Include {
		include[name] = true
	}
	var tools []Tool
	err := s.withSession(ctx, func(ctx context.Context, session *mcp.ClientSession) error {
		for listed, err := range session.Tools(ctx, nil) {
			if err != nil {
				return err
			}
			if len(include) > 0 && !include[listed.Name] {
				continue
			}
			params, _ := json.Marshal(listed.InputSchema)
			tools = append(tools, &mcpTool{set: s, name: listed.Name, description: listed.Description, parameters: params})
		}
		return nil
	})
	if err != nil {
		return nil, fmt.Errorf("%w: MCP tools at %s: %v", ErrConfig, s.url, err)
	}
	return tools, nil
}

func (s *MCPToolSet) call(ctx context.Context, name string, arguments json.RawMessage) string {
	var result *mcp.CallToolResult
	err := s.withSession(ctx, func(ctx context.Context, session *mcp.ClientSession) error {
		var err error
		result, err = session.CallTool(ctx, &mcp.CallToolParams{Name: name, Arguments: arguments})
		return err
	})
	if err != nil {
		return fmt.Sprintf("ERROR: MCP tool call failed: %v", err)
	}
	return formatMCPResult(result)
}

func formatMCPResult(result *mcp.CallToolResult) string {
	var texts []string
	for _, block := range result.Content {
		if text, ok := block.(*mcp.TextContent); ok {
			texts = append(texts, text.Text)
		}
	}
	if len(texts) == 0 && result.StructuredContent != nil {
		if data, err := json.Marshal(result.StructuredContent); err == nil {
			if parsed, err := parseJSON(string(data)); err == nil {
				texts = []string{pyDumps(parsed, true, false)}
			}
		}
	}
	output := strings.Join(texts, "\n")
	if output == "" {
		output = "(no output)"
	}
	if result.IsError {
		return "ERROR: " + output
	}
	return output
}

type headerTransport struct {
	headers map[string]string
	base    http.RoundTripper
}

func (t *headerTransport) RoundTrip(req *http.Request) (*http.Response, error) {
	req = req.Clone(req.Context())
	for k, v := range t.headers {
		req.Header.Set(k, v)
	}
	return t.base.RoundTrip(req)
}

func (s *MCPToolSet) withSession(ctx context.Context, action func(context.Context, *mcp.ClientSession) error) error {
	transports := []MCPTransport{MCPStreamableHTTP, MCPSSE}
	if s.opts.Transport != MCPAuto {
		transports = []MCPTransport{s.opts.Transport}
	}
	httpClient := &http.Client{Transport: &headerTransport{headers: s.opts.Headers, base: http.DefaultTransport}}
	client := mcp.NewClient(&mcp.Implementation{Name: "specificai-harness", Version: "1"}, nil)
	var errs []error
	for _, transport := range transports {
		var t mcp.Transport
		if transport == MCPSSE {
			t = &mcp.SSEClientTransport{Endpoint: s.url, HTTPClient: httpClient}
		} else {
			t = &mcp.StreamableClientTransport{Endpoint: s.url, HTTPClient: httpClient, DisableStandaloneSSE: true, MaxRetries: -1}
		}
		// The SSE stream lives as long as the context it was opened with, so the
		// session gets one deadline covering the connection and the action.
		sessionCtx, cancel := context.WithTimeout(ctx, 2*s.opts.Timeout)
		session, err := client.Connect(sessionCtx, t, nil)
		if err != nil {
			cancel()
			errs = append(errs, fmt.Errorf("%s: %w", transport, err))
			continue
		}
		actionCtx, cancelAction := context.WithTimeout(sessionCtx, s.opts.Timeout)
		err = action(actionCtx, session)
		cancelAction()
		_ = session.Close()
		cancel()
		return err
	}
	return fmt.Errorf("could not connect to MCP server at %s: %w", s.url, errors.Join(errs...))
}

type mcpTool struct {
	set         *MCPToolSet
	name        string
	description string
	parameters  json.RawMessage
}

func (t *mcpTool) Name() string                { return t.name }
func (t *mcpTool) Description() string         { return t.description }
func (t *mcpTool) Parameters() json.RawMessage { return t.parameters }
func (t *mcpTool) Call(ctx context.Context, arguments json.RawMessage) (string, error) {
	return t.set.call(ctx, t.name, arguments), nil
}
