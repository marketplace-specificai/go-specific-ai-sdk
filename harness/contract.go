package harness

import (
	"encoding/json"
	"fmt"
	"os"
	"strings"
)

// ContractFilename is the contract's file name in a model download.
const ContractFilename = "harness_contract.json"

// ReasoningEnforcement is the quality gate on the reasoning that comes with a final answer.
type ReasoningEnforcement struct {
	TemplateMarkers []string `json:"template_markers"`
	MinMarkers      int      `json:"min_markers"`
	MinChars        int      `json:"min_chars"`
	MaxRetries      int      `json:"max_retries"`
}

// Contract is the frozen configuration a model was trained and evaluated with:
// system prompt, tool schemas and loop limits. The platform serves it at
// GET /public/harness-contract/{task_id} and ships it as harness_contract.json
// in the model download. Unknown fields are ignored.
type Contract struct {
	SystemPrompt   string   `json:"system_prompt"`
	InjectedHints  []string `json:"injected_hints"`
	EnrichedPrompt string   `json:"enriched_prompt"`

	ObservationBudget    int  `json:"observation_budget"`
	EnableRecovery       bool `json:"enable_recovery"`
	MaxRecoveryRetries   int  `json:"max_recovery_retries"`
	EnableSimplification bool `json:"enable_simplification"`
	EnableAutoRetry      bool `json:"enable_auto_retry"`

	EnableCompression    bool `json:"enable_compression"`
	CompressionThreshold int  `json:"compression_threshold"`
	KeepRecentTurns      int  `json:"keep_recent_turns"`

	MaxTurns        int `json:"max_turns"`
	MaxOutputTokens int `json:"max_output_tokens"`
	AutonomyLevel   int `json:"autonomy_level"`
	ToolCount       int `json:"tool_count"`

	EnforceReasoning bool                 `json:"enforce_reasoning"`
	Reasoning        ReasoningEnforcement `json:"reasoning"`

	// ToolSchemas are the OpenAI function definitions the model was trained with,
	// kept verbatim because chat templates render them as written.
	ToolSchemas []json.RawMessage `json:"tool_schemas"`
}

// DefaultContract returns a contract with the platform's defaults.
func DefaultContract() *Contract {
	return &Contract{
		InjectedHints:        []string{},
		ObservationBudget:    3000,
		EnableRecovery:       true,
		MaxRecoveryRetries:   2,
		EnableSimplification: true,
		EnableAutoRetry:      true,
		EnableCompression:    true,
		CompressionThreshold: 20000,
		KeepRecentTurns:      4,
		MaxTurns:             12,
		MaxOutputTokens:      1500,
		AutonomyLevel:        2,
		EnforceReasoning:     true,
		Reasoning: ReasoningEnforcement{
			TemplateMarkers: []string{"returning to the question", "constraints", "i found", "therefore"},
			MinMarkers:      3,
			MinChars:        40,
			MaxRetries:      2,
		},
		ToolSchemas: []json.RawMessage{},
	}
}

// ParseContract reads a contract from JSON; missing fields keep their defaults.
func ParseContract(data []byte) (*Contract, error) {
	c := DefaultContract()
	if err := json.Unmarshal(data, c); err != nil {
		return nil, fmt.Errorf("%w: invalid harness contract: %v", ErrConfig, err)
	}
	if _, err := c.toolNames(); err != nil {
		return nil, err
	}
	return c, nil
}

// LoadContract reads a contract file, such as the harness_contract.json of a model download.
func LoadContract(path string) (*Contract, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, fmt.Errorf("%w: read harness contract: %v", ErrConfig, err)
	}
	return ParseContract(data)
}

// SystemMessage is the system prompt the model sees: the enriched prompt, or the prompt plus its hints.
func (c *Contract) SystemMessage() string {
	if c.EnrichedPrompt != "" {
		return c.EnrichedPrompt
	}
	return appendHints(c.SystemPrompt, c.InjectedHints)
}

// ToolNames lists the contract's tools in order.
func (c *Contract) ToolNames() []string {
	names, _ := c.toolNames()
	return names
}

func (c *Contract) toolNames() ([]string, error) {
	names := make([]string, 0, len(c.ToolSchemas))
	for _, raw := range c.ToolSchemas {
		name, err := schemaName(raw)
		if err != nil {
			return nil, err
		}
		names = append(names, name)
	}
	return names, nil
}

func schemaName(raw json.RawMessage) (string, error) {
	var schema struct {
		Function struct {
			Name string `json:"name"`
		} `json:"function"`
	}
	if err := json.Unmarshal(raw, &schema); err != nil || schema.Function.Name == "" {
		return "", fmt.Errorf("%w: tool schema without function.name: %s", ErrConfig, string(raw))
	}
	return schema.Function.Name, nil
}

// appendHints appends hints to the system prompt as a delimited section (hint_generator.inject_hints).
func appendHints(systemPrompt string, hints []string) string {
	if len(hints) == 0 {
		return systemPrompt
	}
	lines := make([]string, len(hints))
	for i, h := range hints {
		lines[i] = "- " + h
	}
	block := "\n## Tool constraints (auto-generated)\n" + strings.Join(lines, "\n")
	if pyStrip(systemPrompt) == "" {
		return strings.TrimLeft(block, "\n")
	}
	return strings.TrimRight(systemPrompt, pyWhitespace) + "\n" + block
}
