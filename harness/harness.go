package harness

import (
	"context"
	"fmt"
	"iter"
	"log/slog"
	"os"
	"time"

	"github.com/marketplace-specificai/go-specific-ai-sdk/internal/httpclient"
	"github.com/marketplace-specificai/go-specific-ai-sdk/platform"
)

// Harness runs an agentic model with the same loop, prompt, tools and limits
// it was trained and evaluated with.
type Harness struct {
	contract *Contract
	loop     *loop
	logger   *slog.Logger
}

// Option configures a Harness.
type Option func(*config)

type config struct {
	taskName, taskID, projectName string
	version                       *float64
	tools                         []Tool
	providers                     []ToolProvider
	contract                      *Contract
	contractFile                  string
	apiKey, baseURL               string
	endpointAPIKey                string
	headers                       map[string]string
	extraBody                     map[string]any
	extraBodySet                  bool
	timeout                       time.Duration
	logger                        *slog.Logger
	enforceReasoning              bool
	enableSimplification          bool
}

// WithTaskName selects the platform task by name; add WithProjectName when several projects have one.
func WithTaskName(name string) Option { return func(c *config) { c.taskName = name } }

// WithTaskID selects the platform task by id.
func WithTaskID(id string) Option { return func(c *config) { c.taskID = id } }

// WithProjectName is the project of WithTaskName.
func WithProjectName(name string) Option { return func(c *config) { c.projectName = name } }

// WithVersion is the version whose contract NewFromEndpoint fetches; the deployed one by default.
func WithVersion(v float64) Option { return func(c *config) { c.version = &v } }

// WithTools adds tool implementations: Func, NewTool or your own Tool.
func WithTools(tools ...Tool) Option {
	return func(c *config) { c.tools = append(c.tools, tools...) }
}

// WithToolProviders adds MCPTools, HTTPTools or your own ToolProvider.
func WithToolProviders(providers ...ToolProvider) Option {
	return func(c *config) { c.providers = append(c.providers, providers...) }
}

// WithContract uses this contract instead of fetching it from the platform.
func WithContract(contract *Contract) Option { return func(c *config) { c.contract = contract } }

// WithContractFile reads the contract from a file, such as the harness_contract.json of a model download.
func WithContractFile(path string) Option { return func(c *config) { c.contractFile = path } }

// WithAPIKey is the platform API key (default SPECIFIC_AI_API_KEY).
func WithAPIKey(key string) Option { return func(c *config) { c.apiKey = key } }

// WithBaseURL is the platform address (default SPECIFIC_AI_BASE_URL).
func WithBaseURL(url string) Option { return func(c *config) { c.baseURL = url } }

// WithEndpointAPIKey is the API key of the OpenAI-compatible server, if it wants one.
func WithEndpointAPIKey(key string) Option { return func(c *config) { c.endpointAPIKey = key } }

// WithHeaders adds headers to every model call.
func WithHeaders(headers map[string]string) Option { return func(c *config) { c.headers = headers } }

// WithExtraBody sets extra request fields for every model call. The default
// turns thinking off, as in the platform's evaluation; nil sends none.
func WithExtraBody(body map[string]any) Option {
	return func(c *config) { c.extraBody, c.extraBodySet = body, true }
}

// WithTimeout is the timeout of one model call (default 120s).
func WithTimeout(d time.Duration) Option { return func(c *config) { c.timeout = d } }

// WithLogger receives warnings, such as a tool the contract does not list (default slog.Default()).
func WithLogger(l *slog.Logger) Option { return func(c *config) { c.logger = l } }

// WithEnforceReasoning rejects final answers whose reasoning does not follow
// the contract's template, up to its retry limit. Off by default, as in the
// platform's evaluation of a trained model; the contract's own flag records
// how its teacher trajectories were generated.
func WithEnforceReasoning(on bool) Option { return func(c *config) { c.enforceReasoning = on } }

// WithSimplification simplifies tool outputs before the model sees them
// instead of only truncating them. Off by default, as in the platform's evaluation.
func WithSimplification(on bool) Option { return func(c *config) { c.enableSimplification = on } }

func newConfig(opts []Option) *config {
	c := &config{timeout: 120 * time.Second, logger: slog.Default()}
	for _, opt := range opts {
		opt(c)
	}
	if c.apiKey == "" {
		c.apiKey = os.Getenv("SPECIFIC_AI_API_KEY")
	}
	if c.baseURL == "" {
		c.baseURL = os.Getenv("SPECIFIC_AI_BASE_URL")
	}
	if !c.extraBodySet {
		c.extraBody = noThinkingExtraBody()
	}
	return c
}

func (c *config) platform() (*platform.Client, error) {
	if c.baseURL == "" || c.apiKey == "" {
		return nil, fmt.Errorf("%w: the platform needs WithBaseURL and WithAPIKey (or SPECIFIC_AI_BASE_URL and SPECIFIC_AI_API_KEY)", ErrConfig)
	}
	http, err := httpclient.New(c.baseURL, httpclient.WithAPIKey(c.apiKey))
	if err != nil {
		return nil, fmt.Errorf("%w: %v", ErrConfig, err)
	}
	return platform.NewClient(http), nil
}

// explicitContract is the contract passed in code, or nil.
func (c *config) explicitContract() (*Contract, error) {
	if c.contract != nil {
		return c.contract, nil
	}
	if c.contractFile != "" {
		return LoadContract(c.contractFile)
	}
	return nil, nil
}

// New uses the deployed version of a platform task. Its contract is fetched
// unless WithContract or WithContractFile gives one.
//
//	h, err := harness.New(ctx,
//		harness.WithTaskName("restaurant-agent"),
//		harness.WithTools(search),
//	)
func New(ctx context.Context, opts ...Option) (*Harness, error) {
	c := newConfig(opts)
	p, err := c.platform()
	if err != nil {
		return nil, err
	}
	taskID, err := resolveTaskID(ctx, p, c.taskID, c.taskName, c.projectName)
	if err != nil {
		return nil, err
	}
	modelID, chatURL, err := fetchEndpoint(ctx, p, taskID)
	if err != nil {
		return nil, err
	}
	contract, err := c.explicitContract()
	if err != nil {
		return nil, err
	}
	if contract == nil {
		if contract, err = fetchContract(ctx, p, taskID, versionOf(modelID)); err != nil {
			return nil, err
		}
	}
	model := &OpenAIModel{BaseURL: chatURL, Model: modelID, APIKey: c.apiKey, Headers: c.headers, ExtraBody: c.extraBody, Timeout: c.timeout}
	return build(ctx, model, contract, c)
}

// NewFromEndpoint uses any OpenAI-compatible chat completions server, such as
// a downloaded model served on vLLM. endpointURL is the server's base URL
// (e.g. http://localhost:8000/v1) and model the name it serves.
//
// Pass the contract with WithContractFile (the download's harness_contract.json)
// or WithContract; otherwise WithTaskName and the platform API key fetch it.
func NewFromEndpoint(ctx context.Context, endpointURL, model string, opts ...Option) (*Harness, error) {
	c := newConfig(opts)
	contract, err := c.explicitContract()
	if err != nil {
		return nil, err
	}
	if contract == nil {
		if c.taskName == "" && c.taskID == "" {
			return nil, fmt.Errorf("%w: pass the harness contract (WithContractFile with the model download's harness_contract.json), "+
				"or WithTaskName and a platform API key to fetch it", ErrConfig)
		}
		p, err := c.platform()
		if err != nil {
			return nil, err
		}
		taskID, err := resolveTaskID(ctx, p, c.taskID, c.taskName, c.projectName)
		if err != nil {
			return nil, err
		}
		if contract, err = fetchContract(ctx, p, taskID, c.version); err != nil {
			return nil, err
		}
	}
	chat := &OpenAIModel{BaseURL: endpointURL, Model: model, APIKey: c.endpointAPIKey, Headers: c.headers, ExtraBody: c.extraBody, Timeout: c.timeout}
	return build(ctx, chat, contract, c)
}

// NewWithModel uses your own ChatModel, for a backend that is not OpenAI compatible.
func NewWithModel(ctx context.Context, model ChatModel, contract *Contract, opts ...Option) (*Harness, error) {
	if contract == nil {
		return nil, fmt.Errorf("%w: a contract is required", ErrConfig)
	}
	return build(ctx, model, contract, newConfig(opts))
}

func build(ctx context.Context, model ChatModel, source *Contract, c *config) (*Harness, error) {
	contract := *source
	contract.EnforceReasoning = c.enforceReasoning
	contract.EnableSimplification = c.enableSimplification
	reg, err := buildRegistry(ctx, &contract, c.tools, c.providers, c.logger)
	if err != nil {
		return nil, err
	}
	return &Harness{
		contract: &contract,
		loop:     &loop{model: model, contract: &contract, tools: reg, index: indexSchemas(reg.schemas)},
		logger:   c.logger,
	}, nil
}

// Contract is the contract the harness runs with.
func (h *Harness) Contract() *Contract { return h.contract }

// Conversation starts a new conversation.
func (h *Harness) Conversation(opts ...ConversationOption) *Conversation {
	c := &Conversation{loop: h.loop, logger: h.logger}
	for _, opt := range opts {
		opt(c)
	}
	return c
}

// Run sends one message in a fresh conversation, yielding each event.
func (h *Harness) Run(ctx context.Context, message string) iter.Seq2[Event, error] {
	return h.Conversation().Send(ctx, message)
}

// Ask sends one message in a fresh conversation and returns the final answer.
func (h *Harness) Ask(ctx context.Context, message string) (*FinalAnswer, error) {
	return h.Conversation().Ask(ctx, message)
}
