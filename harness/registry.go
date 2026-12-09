package harness

import (
	"context"
	"encoding/json"
	"fmt"
	"log/slog"
	"strings"
)

// registry is the schemas sent to the model and dispatch by tool name.
type registry struct {
	schemas []json.RawMessage
	tools   map[string]Tool
}

func (r *registry) call(ctx context.Context, name string, arguments json.RawMessage) (string, error) {
	t, ok := r.tools[name]
	if !ok {
		return "ERROR: unknown tool " + pyReprString(name), nil
	}
	return t.Call(ctx, arguments)
}

// buildRegistry matches the supplied tools against the contract. Contract
// schemas win: every contract tool needs an implementation with the same name,
// otherwise ErrConfig. Tools the contract does not list are offered too, with
// their own schema and a warning, since the model never saw them.
func buildRegistry(ctx context.Context, contract *Contract, tools []Tool, providers []ToolProvider, logger *slog.Logger) (*registry, error) {
	contractNames, err := contract.toolNames()
	if err != nil {
		return nil, err
	}
	named := map[string]Tool{}
	var order []string
	var catchAll []*HTTPToolSet

	add := func(t Tool) error {
		if t.Name() == FinalAnswerToolName {
			return fmt.Errorf("%w: 'final_answer' is the harness's built-in tool; rename your tool", ErrConfig)
		}
		if _, dup := named[t.Name()]; dup {
			return fmt.Errorf("%w: tool %q is supplied more than once", ErrConfig, t.Name())
		}
		named[t.Name()] = t
		order = append(order, t.Name())
		return nil
	}

	for _, t := range tools {
		if err := add(t); err != nil {
			return nil, err
		}
	}
	for _, p := range providers {
		if set, ok := p.(*HTTPToolSet); ok && set.isCatchAll() {
			catchAll = append(catchAll, set)
			continue
		}
		provided, err := p.Tools(ctx, contractNames)
		if err != nil {
			return nil, err
		}
		for _, t := range provided {
			if err := add(t); err != nil {
				return nil, err
			}
		}
	}
	if len(catchAll) > 1 {
		return nil, fmt.Errorf("%w: only one HTTPTools without Tools can serve the remaining contract tools", ErrConfig)
	}

	reg := &registry{schemas: append([]json.RawMessage(nil), contract.ToolSchemas...), tools: map[string]Tool{}}
	var missing []string
	for _, name := range contractNames {
		switch {
		case named[name] != nil:
			reg.tools[name] = named[name]
			delete(named, name)
		case len(catchAll) == 1:
			reg.tools[name] = catchAll[0].Tool(name)
		default:
			missing = append(missing, name)
		}
	}
	if len(missing) > 0 {
		return nil, fmt.Errorf("%w: the model was trained with tools that have no implementation: %s; "+
			"pass a tool, MCPTools or HTTPTools that provides each of them", ErrConfig, strings.Join(missing, ", "))
	}
	for _, name := range order {
		extra, ok := named[name]
		if !ok {
			continue
		}
		logger.Warn("tool is not in the harness contract; the model was not trained with it", "tool", name)
		reg.schemas = append(reg.schemas, toolSchema(extra))
		reg.tools[name] = extra
	}
	return reg, nil
}
