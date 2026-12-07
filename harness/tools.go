package harness

import (
	"context"
	"encoding/json"
	"fmt"

	"github.com/google/jsonschema-go/jsonschema"
)

// Tool is one callable tool.
type Tool interface {
	Name() string
	Description() string
	// Parameters is the JSON Schema of the arguments; nil when only the contract's schema applies.
	Parameters() json.RawMessage
	// Call runs the tool with the model's arguments (a JSON object). Return an
	// error, or text starting with "ERROR:", on failure.
	Call(ctx context.Context, arguments json.RawMessage) (string, error)
}

// ToolProvider supplies tools discovered at setup (an MCP server) or serves
// contract tools by name (an HTTP API).
type ToolProvider interface {
	Tools(ctx context.Context, contractToolNames []string) ([]Tool, error)
}

func toolSchema(t Tool) json.RawMessage {
	params := t.Parameters()
	if len(params) == 0 {
		params = json.RawMessage(`{"type": "object", "properties": {}}`)
	}
	schema, _ := json.Marshal(map[string]any{
		"type": "function",
		"function": map[string]any{
			"name":        t.Name(),
			"description": t.Description(),
			"parameters":  params,
		},
	})
	return schema
}

type funcTool struct {
	name        string
	description string
	parameters  json.RawMessage
	resolved    *jsonschema.Resolved
	call        func(ctx context.Context, arguments json.RawMessage) (any, error)
}

func (t *funcTool) Name() string                { return t.name }
func (t *funcTool) Description() string         { return t.description }
func (t *funcTool) Parameters() json.RawMessage { return t.parameters }

func (t *funcTool) Call(ctx context.Context, arguments json.RawMessage) (string, error) {
	if t.resolved != nil {
		var instance map[string]any
		if err := json.Unmarshal(arguments, &instance); err != nil {
			return fmt.Sprintf("ERROR: invalid arguments for %s: %v", t.name, err), nil
		}
		if err := t.resolved.Validate(instance); err != nil {
			return fmt.Sprintf("ERROR: invalid arguments for %s: %v", t.name, err), nil
		}
	}
	value, err := t.call(ctx, arguments)
	if err != nil {
		return "", err
	}
	return toObservation(value)
}

// Func makes a tool of a Go function. The argument schema is derived from T,
// a struct whose json tags name the parameters and whose jsonschema tags
// describe them; fields without omitempty are required:
//
//	type SearchArgs struct {
//		Area string `json:"area" jsonschema:"Part of town"`
//	}
//	search := harness.Func("search_restaurant", "Find restaurants.",
//		func(ctx context.Context, args SearchArgs) (any, error) { ... })
//
// Arguments that do not match the schema are answered with an error the model
// can correct. The return value is the observation: a string as it is,
// anything else as JSON. Func panics when T cannot be described by a JSON Schema.
func Func[T any](name, description string, fn func(ctx context.Context, args T) (any, error)) Tool {
	schema, err := jsonschema.For[T](nil)
	if err != nil {
		panic(fmt.Sprintf("harness.Func %s: %v", name, err))
	}
	return newFuncTool(name, description, schema, func(ctx context.Context, arguments json.RawMessage) (any, error) {
		var args T
		if err := json.Unmarshal(arguments, &args); err != nil {
			return fmt.Sprintf("ERROR: invalid arguments for %s: %v", name, err), nil
		}
		return fn(ctx, args)
	})
}

// NewTool makes a tool of a function that takes the arguments as a map, with
// a hand-written JSON Schema (nil when the contract's schema is enough).
// NewTool panics when parameters is not a valid JSON Schema.
func NewTool(name, description string, parameters map[string]any, fn func(ctx context.Context, args map[string]any) (any, error)) Tool {
	var schema *jsonschema.Schema
	if parameters != nil {
		data, _ := json.Marshal(parameters)
		schema = &jsonschema.Schema{}
		if err := json.Unmarshal(data, schema); err != nil {
			panic(fmt.Sprintf("harness.NewTool %s: invalid parameters schema: %v", name, err))
		}
	}
	return newFuncTool(name, description, schema, func(ctx context.Context, arguments json.RawMessage) (any, error) {
		args := map[string]any{}
		if err := json.Unmarshal(arguments, &args); err != nil {
			return fmt.Sprintf("ERROR: invalid arguments for %s: %v", name, err), nil
		}
		return fn(ctx, args)
	})
}

func newFuncTool(name, description string, schema *jsonschema.Schema, call func(context.Context, json.RawMessage) (any, error)) Tool {
	t := &funcTool{name: name, description: description, call: call}
	if schema != nil {
		resolved, err := schema.Resolve(nil)
		if err != nil {
			panic(fmt.Sprintf("harness tool %s: %v", name, err))
		}
		t.resolved = resolved
		t.parameters, _ = json.Marshal(schema)
	}
	return t
}

// toObservation is a tool's return value as the text the model observes.
func toObservation(value any) (string, error) {
	switch v := value.(type) {
	case nil:
		return "", nil
	case string:
		return v, nil
	case []byte:
		return string(v), nil
	}
	data, err := json.Marshal(value)
	if err != nil {
		return "", fmt.Errorf("tool result is not JSON serializable: %w", err)
	}
	parsed, err := parseJSON(string(data))
	if err != nil {
		return string(data), nil
	}
	return pyDumps(parsed, false, false), nil
}
