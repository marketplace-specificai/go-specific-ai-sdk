package platform

import (
	"context"
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"sort"
	"strings"
	"sync"

	"github.com/marketplace-specificai/go-specific-ai-sdk/internal/httpclient"
)

// ErrNotAgentic is returned when tool sources are given for a task whose autonomy level
// is not agentic (2 to 4).
var ErrNotAgentic = errors.New("agent_config.tool_sources need an agentic autonomy_level (2 to 4)")

// checkAgenticSettings refuses an agent config on a task that is not agentic, before
// anything is sent.
func checkAgenticSettings(autonomyLevel int, cfg *AgentConfig) error {
	if cfg == nil || len(cfg.ToolSources) == 0 {
		return nil
	}
	if !IsAgenticAutonomyLevel(autonomyLevel) {
		return ErrNotAgentic
	}
	return nil
}

// TaskManager manages tasks on the SpecificAI platform.
type TaskManager struct {
	client   *httpclient.Client
	clientID string

	limitsMu sync.Mutex
	limits   *NameLimits
}

// Create creates one or more tasks under a project. A TaskName longer than the
// platform accepts (100 characters by default) is refused before any request is sent.
func (m *TaskManager) Create(ctx context.Context, projectName string, tasks []TaskCreate, projectGoal string) (*CreateTasksResponse, error) {
	names := make([]string, len(tasks))
	for i, t := range tasks {
		names[i] = t.TaskName
		if err := checkAgenticSettings(t.AutonomyLevel, t.AgentConfig); err != nil {
			return nil, fmt.Errorf("task %q: %w", t.TaskName, err)
		}
	}
	if err := m.checkTaskNames(ctx, names...); err != nil {
		return nil, err
	}
	taskPayloads := make([]map[string]any, len(tasks))
	for i, t := range tasks {
		b, _ := json.Marshal(t)
		var m map[string]any
		json.Unmarshal(b, &m)
		if t.SubGroupName == "" {
			// The backend requires the Task name on every task.
			m["sub_group_name"] = t.TaskName
		}
		// A nil slice marshals to null, which the backend rejects for its list fields.
		for _, key := range []string{"datasets", "benchmarks", "task_languages", "manual_model_predictions"} {
			if m[key] == nil {
				m[key] = []string{}
			}
		}
		taskPayloads[i] = m
	}

	payload := map[string]any{
		"client_id":    m.clientID,
		"group_name":   projectName,
		"project_goal": projectGoal,
		"tasks":        taskPayloads,
	}

	var resp CreateTasksResponse
	err := m.client.DoJSON(ctx, httpclient.RequestParams{
		Method: "POST", Path: "/create_llm_usecase", JSONBody: payload,
	}, &resp)
	return &resp, err
}

// List returns all tasks grouped by project.
func (m *TaskManager) List(ctx context.Context) ([]TaskGroup, error) {
	body, _, err := m.client.Do(ctx, httpclient.RequestParams{
		Method: "POST", Path: "/llm_usecases", JSONBody: map[string]any{"value": m.clientID},
	})
	if err != nil {
		return nil, err
	}
	var groups []TaskGroup
	if err := json.Unmarshal(body, &groups); err != nil {
		return nil, fmt.Errorf("parse task groups: %w", err)
	}
	return groups, nil
}

// Get fetches a single task by ID.
func (m *TaskManager) Get(ctx context.Context, taskID string) (*Task, error) {
	body, _, err := m.client.Do(ctx, httpclient.RequestParams{
		Method: "POST", Path: "/llm_usecase_info",
		JSONBody: map[string]any{"client_id": m.clientID, "llm_usecase_id": taskID},
	})
	if err != nil {
		return nil, err
	}

	var wrapper struct {
		Task Task `json:"llm_usecase"`
	}
	if err := json.Unmarshal(body, &wrapper); err == nil && wrapper.Task.TaskID != "" {
		return &wrapper.Task, nil
	}
	var task Task
	if err := json.Unmarshal(body, &task); err != nil {
		return nil, fmt.Errorf("parse task: %w", err)
	}
	return &task, nil
}

// EditParams holds the mutable fields for editing a task.
type EditParams struct {
	TaskName      *string
	TaskGoal      *string
	TaskType      *string
	ProjectName   *string
	IsMultilabel  *bool
	TaskLanguages []string
	// AutonomyLevel (1 to 4) and AgentConfig are only sent when set. AgentConfig's
	// tool sources need an agentic autonomy level, given here or already stored.
	AutonomyLevel *int
	AgentConfig   *AgentConfig
}

// Edit updates mutable task fields. A new TaskName longer than the platform
// accepts (100 characters by default) is refused before the update is sent.
func (m *TaskManager) Edit(ctx context.Context, taskID string, params EditParams) (map[string]any, error) {
	current, err := m.Get(ctx, taskID)
	if err != nil {
		return nil, fmt.Errorf("fetch current task for edit: %w", err)
	}
	effectiveLevel := 0
	if current.AutonomyLevel != nil {
		effectiveLevel = *current.AutonomyLevel
	}
	if params.AutonomyLevel != nil {
		effectiveLevel = *params.AutonomyLevel
	}
	if err := checkAgenticSettings(effectiveLevel, params.AgentConfig); err != nil {
		return nil, err
	}
	// The task's own name is kept even if it predates the limit.
	if params.TaskName != nil && *params.TaskName != current.TaskName {
		if err := m.checkTaskNames(ctx, *params.TaskName); err != nil {
			return nil, err
		}
	}

	taskName := current.TaskName
	if params.TaskName != nil {
		taskName = *params.TaskName
	}
	taskType := current.TaskType
	if params.TaskType != nil {
		taskType = *params.TaskType
	}
	taskGoal := current.TaskGoal
	if params.TaskGoal != nil {
		taskGoal = *params.TaskGoal
	}
	projectName := current.ProjectName
	if params.ProjectName != nil {
		projectName = *params.ProjectName
	}
	isMultilabel := false
	if current.IsMultilabel != nil {
		isMultilabel = *current.IsMultilabel
	}
	if params.IsMultilabel != nil {
		isMultilabel = *params.IsMultilabel
	}
	taskLanguages := current.TaskLanguages
	if params.TaskLanguages != nil {
		taskLanguages = params.TaskLanguages
	}

	payload := map[string]any{
		"usecase_id":        taskID,
		"client_id":         m.clientID,
		"usecase_name":      taskName,
		"usecase_goal":      taskGoal,
		"task_type":         taskType,
		"group_name":        projectName,
		"is_multilabel":     isMultilabel,
		"classify_speakers": false,
		"task_languages":    taskLanguages,
	}
	if params.AutonomyLevel != nil {
		payload["autonomy_level"] = *params.AutonomyLevel
	}
	if params.AgentConfig != nil {
		payload["agent_config"] = params.AgentConfig
	}

	var resp map[string]any
	err = m.client.DoJSON(ctx, httpclient.RequestParams{
		Method: "POST", Path: "/update_llm_usecase", JSONBody: payload,
	}, &resp)
	return resp, err
}

// DiscoverAgentToolsParams holds parameters for DiscoverAgentTools.
type DiscoverAgentToolsParams struct {
	// Type is ToolSourceMCP for an MCP server URL or ToolSourceSwagger for an OpenAPI spec URL.
	Type string
	URL  string
	// Headers are optional request headers (e.g. Authorization) forwarded to the server.
	Headers map[string]string
	// TimeoutSeconds is the optional discovery timeout (backend default when 0).
	TimeoutSeconds float64
}

// DiscoverAgentTools lists the tools an MCP server or an OpenAPI (Swagger) spec exposes:
// the same live discovery the Agent Config wizard step runs. Failures come back as
// Success=false with Error.
func (m *TaskManager) DiscoverAgentTools(ctx context.Context, params DiscoverAgentToolsParams) (*DiscoverToolsResponse, error) {
	payload := map[string]any{"type": params.Type, "url": params.URL}
	if len(params.Headers) > 0 {
		payload["headers"] = params.Headers
	}
	if params.TimeoutSeconds > 0 {
		payload["timeout_seconds"] = params.TimeoutSeconds
	}
	var resp DiscoverToolsResponse
	err := m.client.DoJSON(ctx, httpclient.RequestParams{
		Method: "POST", Path: "/agent-tools/discover", JSONBody: payload,
	}, &resp)
	if err != nil {
		return nil, err
	}
	return &resp, nil
}

// ToolSourceParams describes one agent_config.tool_sources entry for BuildToolSource.
type ToolSourceParams struct {
	// Type is ToolSourceMCP, ToolSourceSwagger or ToolSourceManual.
	Type string
	// URL is the discovery URL of an mcp / swagger source.
	URL string
	// Tools are the names of the discovered tools the agent may call. Empty: all.
	Tools []string
	// ExecutionURL is where the tools are called at run time. Default for mcp: URL.
	ExecutionURL string
	// ToolsJSON (manual only) holds the tool definitions as a JSON array.
	ToolsJSON string
	// Headers are optional request headers forwarded to the discovery server.
	Headers map[string]string
}

// BuildToolSource builds one agent_config.tool_sources entry the way the Agent Config
// step does. For mcp / swagger sources the tools are discovered live at URL and stored
// with the selection, so the task reads the same in the GUI; Tools must name discovered
// tools (all of them when empty). A manual source needs ToolsJSON and ExecutionURL.
func (m *TaskManager) BuildToolSource(ctx context.Context, params ToolSourceParams) (*ToolSource, error) {
	var discovered []DiscoveredTool
	switch params.Type {
	case ToolSourceManual:
		if params.ToolsJSON == "" {
			return nil, errors.New("a manual tool source needs ToolsJSON")
		}
		if params.ExecutionURL == "" {
			return nil, errors.New("a manual tool source needs ExecutionURL")
		}
	case ToolSourceMCP, ToolSourceSwagger:
		if params.URL == "" {
			return nil, fmt.Errorf("a %s tool source needs URL", params.Type)
		}
		found, err := m.DiscoverAgentTools(ctx, DiscoverAgentToolsParams{Type: params.Type, URL: params.URL, Headers: params.Headers})
		if err != nil {
			return nil, err
		}
		if !found.Success {
			if found.Error != "" {
				return nil, errors.New(found.Error)
			}
			return nil, fmt.Errorf("no tools were discovered at %s", params.URL)
		}
		discovered = found.Tools
		known := make(map[string]bool, len(discovered))
		names := make([]string, 0, len(discovered))
		for _, tool := range discovered {
			known[tool.Name] = true
			names = append(names, tool.Name)
		}
		var unknown []string
		for _, name := range params.Tools {
			if !known[name] {
				unknown = append(unknown, name)
			}
		}
		if len(unknown) > 0 {
			sort.Strings(unknown)
			return nil, fmt.Errorf("%s exposes no tool named %s; it exposes %s", params.URL, strings.Join(unknown, ", "), strings.Join(names, ", "))
		}
	default:
		return nil, fmt.Errorf("unknown tool source type %q", params.Type)
	}
	if discovered == nil {
		discovered = []DiscoveredTool{}
	}
	selected := params.Tools
	if selected == nil {
		selected = []string{}
	}
	return &ToolSource{
		ID:                     newSourceID(),
		Type:                   params.Type,
		DiscoveryURL:           params.URL,
		ExecutionURL:           params.ExecutionURL,
		UseSameMCPForExecution: params.Type == ToolSourceMCP && params.ExecutionURL == "",
		ToolsJSON:              params.ToolsJSON,
		Tools:                  discovered,
		SelectedTools:          selected,
	}, nil
}

func newSourceID() string {
	b := make([]byte, 16)
	if _, err := rand.Read(b); err != nil {
		panic(fmt.Sprintf("crypto/rand: %v", err))
	}
	return hex.EncodeToString(b)
}

// SaveTeacherAndPrompt saves the teacher model and prompt for a task.
func (m *TaskManager) SaveTeacherAndPrompt(ctx context.Context, taskID, teacher, prompt string, provider ModelProvider, teacherDisplay string) (map[string]any, error) {
	return m.SaveTeacher(ctx, SaveTeacherParams{
		TaskID: taskID, Teacher: teacher, Prompt: prompt, Provider: provider, TeacherDisplay: teacherDisplay,
	})
}

// SaveTeacherParams configures SaveTeacher.
type SaveTeacherParams struct {
	TaskID         string
	Teacher        string
	Prompt         string
	Provider       ModelProvider
	TeacherDisplay string
	// TeacherSystemPrompt is the system prompt the teacher runs with. An agentic
	// task's teacher usually needs one (how and when to call its tools); nil keeps
	// the task's current system prompt.
	TeacherSystemPrompt *string
}

// SaveTeacher saves the teacher model, prompt and (optionally) the teacher's system
// prompt for a task. Required before training.
func (m *TaskManager) SaveTeacher(ctx context.Context, params SaveTeacherParams) (map[string]any, error) {
	provider := params.Provider
	if provider == "" {
		provider = ModelProviderOpenAI
	}
	payload := map[string]any{
		"client_id":       m.clientID,
		"llm_usecase_id":  params.TaskID,
		"teacher":         params.Teacher,
		"prompt":          params.Prompt,
		"provider":        string(provider),
		"teacher_display": params.TeacherDisplay,
	}
	if params.TeacherSystemPrompt != nil {
		payload["teacher_system_prompt"] = *params.TeacherSystemPrompt
	}

	var resp map[string]any
	err := m.client.DoJSON(ctx, httpclient.RequestParams{
		Method: "POST", Path: "/save_teacher_and_prompt", JSONBody: payload,
	}, &resp)
	return resp, err
}

// SetComparisonConfig configures comparison mode for a task.
func (m *TaskManager) SetComparisonConfig(ctx context.Context, taskID string, compareWithTeacher, compareWithResultsFile bool, responseParser string) (map[string]any, error) {
	if compareWithTeacher && responseParser == "" {
		return nil, fmt.Errorf("response_parser is required when compareWithTeacher is true")
	}

	if compareWithTeacher && responseParser != "" {
		task, err := m.Get(ctx, taskID)
		if err != nil {
			return nil, err
		}
		err = m.client.DoJSON(ctx, httpclient.RequestParams{
			Method: "POST", Path: "/validate-code",
			JSONBody: map[string]any{
				"code":           responseParser,
				"raw_response":   "example",
				"client_id":      m.clientID,
				"llm_usecase_id": taskID,
				"task_type":      task.TaskType,
			},
		}, nil)
		if err != nil {
			return nil, err
		}
	}

	var option string
	switch {
	case compareWithTeacher && compareWithResultsFile:
		option = "all"
	case compareWithTeacher:
		option = "teacher"
	case compareWithResultsFile:
		option = "manual_model_predictions"
	default:
		option = "none"
	}

	return m.UpdateComparisonModeOption(ctx, taskID, option)
}

// UpdateComparisonModeOption updates the comparison mode option.
func (m *TaskManager) UpdateComparisonModeOption(ctx context.Context, taskID, option string) (map[string]any, error) {
	_, err := m.UpdateComparisonMode(ctx, taskID, option != "none")
	if err != nil {
		return nil, err
	}

	payload := map[string]any{
		"client_id":              m.clientID,
		"llm_usecase_id":         taskID,
		"comparison_mode_option": option,
	}
	var resp map[string]any
	err = m.client.DoJSON(ctx, httpclient.RequestParams{
		Method: "POST", Path: "/update_comparison_mode_option", JSONBody: payload,
	}, &resp)
	return resp, err
}

// UpdateComparisonMode toggles the comparison mode flag.
func (m *TaskManager) UpdateComparisonMode(ctx context.Context, taskID string, comparisonMode bool) (map[string]any, error) {
	payload := map[string]any{
		"client_id":       m.clientID,
		"llm_usecase_id":  taskID,
		"comparison_mode": comparisonMode,
	}
	var resp map[string]any
	err := m.client.DoJSON(ctx, httpclient.RequestParams{
		Method: "POST", Path: "/update_comparison_mode", JSONBody: payload,
	}, &resp)
	return resp, err
}

// Delete removes a task.
func (m *TaskManager) Delete(ctx context.Context, taskID string) (map[string]any, error) {
	var resp map[string]any
	err := m.client.DoJSON(ctx, httpclient.RequestParams{
		Method: "POST", Path: "/delete_llm_usecase",
		JSONBody: map[string]any{"client_id": m.clientID, "usecase_id": taskID},
	}, &resp)
	return resp, err
}
