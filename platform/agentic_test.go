package platform

import (
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/marketplace-specificai/go-specific-ai-sdk/internal/httpclient"
)

const (
	agenticTaskID = "6adf699f4911ab4e31f737ba"
	mcpURL        = "https://mcp.example.com/mcp"
)

var discovered = map[string]any{
	"success":   true,
	"transport": "streamable-http",
	"tools": []map[string]any{
		{"name": "find_hotel", "description": "Search hotels", "input_schema": map[string]any{"type": "object"}},
		{"name": "book_hotel", "description": "Book a hotel"},
	},
}

func agenticUsecase(level int) map[string]any {
	return map[string]any{
		"llm_usecase": map[string]any{
			"_id":            agenticTaskID,
			"usecase_name":   "MultiWOZ agent",
			"usecase_goal":   "Help travellers book",
			"task_type":      "SummarizationResponse",
			"group_name":     "Agents",
			"autonomy_level": level,
			"agent_config": map[string]any{
				"tool_sources": []map[string]any{{
					"id": "src1", "type": "mcp", "discovery_url": mcpURL,
					"use_same_mcp_for_execution": true,
					"tools":                      discovered["tools"],
					"selected_tools":             []string{"find_hotel"},
				}},
			},
		},
	}
}

func TestTask_AgenticFields(t *testing.T) {
	hc := newTestClient(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		json.NewEncoder(w).Encode(agenticUsecase(3))
	}))
	tm := &TaskManager{client: hc, clientID: defaultClientID}

	task, err := tm.Get(context.Background(), agenticTaskID)
	if err != nil {
		t.Fatal(err)
	}
	if !task.IsAgentic() || task.AutonomyLevel == nil || *task.AutonomyLevel != 3 {
		t.Fatalf("expected agentic level 3, got %+v", task.AutonomyLevel)
	}
	src := task.AgentConfig.ToolSources[0]
	if src.DiscoveryURL != mcpURL || len(src.Tools) != 2 || src.Tools[1].Name != "book_hotel" {
		t.Fatalf("unexpected tool source %+v", src)
	}
	if len(src.SelectedTools) != 1 || src.SelectedTools[0] != "find_hotel" {
		t.Fatalf("unexpected selection %v", src.SelectedTools)
	}
	plain := Task{}
	if plain.IsAgentic() {
		t.Fatal("task without autonomy level must not be agentic")
	}
	for level, want := range map[int]bool{1: false, 2: true, 3: true, 4: true, 5: false, 0: false} {
		if IsAgenticAutonomyLevel(level) != want {
			t.Errorf("IsAgenticAutonomyLevel(%d) = %v", level, !want)
		}
	}
}

func TestTaskManager_DiscoverAgentTools(t *testing.T) {
	var got map[string]any
	hc := newTestClient(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/agent-tools/discover" {
			t.Errorf("unexpected path %s", r.URL.Path)
		}
		json.NewDecoder(r.Body).Decode(&got)
		json.NewEncoder(w).Encode(discovered)
	}))
	tm := &TaskManager{client: hc, clientID: defaultClientID}

	found, err := tm.DiscoverAgentTools(context.Background(), DiscoverAgentToolsParams{
		Type: ToolSourceMCP, URL: mcpURL, Headers: map[string]string{"Authorization": "Bearer x"}, TimeoutSeconds: 12,
	})
	if err != nil {
		t.Fatal(err)
	}
	if !found.Success || found.Transport != "streamable-http" || len(found.Tools) != 2 {
		t.Fatalf("unexpected response %+v", found)
	}
	if found.Tools[0].InputSchema["type"] != "object" {
		t.Fatalf("input_schema not parsed: %+v", found.Tools[0])
	}
	if got["type"] != "mcp" || got["url"] != mcpURL || got["timeout_seconds"] != float64(12) {
		t.Fatalf("unexpected request body %v", got)
	}
	if headers, _ := got["headers"].(map[string]any); headers["Authorization"] != "Bearer x" {
		t.Fatalf("headers not forwarded: %v", got["headers"])
	}
}

func TestTaskManager_SaveTeacher_SystemPromptOnlyWhenGiven(t *testing.T) {
	var bodies []map[string]any
	hc := newTestClient(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/save_teacher_and_prompt" {
			t.Errorf("unexpected path %s", r.URL.Path)
		}
		var got map[string]any
		json.NewDecoder(r.Body).Decode(&got)
		bodies = append(bodies, got)
		json.NewEncoder(w).Encode(map[string]any{"success": true})
	}))
	tm := &TaskManager{client: hc, clientID: defaultClientID}

	if _, err := tm.SaveTeacherAndPrompt(context.Background(), "t1", "claude-sonnet-4-6", "{{example}}", ModelProvider("anthropic"), ""); err != nil {
		t.Fatal(err)
	}
	if _, present := bodies[0]["teacher_system_prompt"]; present {
		t.Fatalf("system prompt sent although not given: %v", bodies[0])
	}

	system := "You are a travel agent. Use your tools, then answer."
	if _, err := tm.SaveTeacher(context.Background(), SaveTeacherParams{
		TaskID: "t1", Teacher: "claude-sonnet-4-6", Prompt: "{{example}}", Provider: ModelProvider("anthropic"), TeacherSystemPrompt: &system,
	}); err != nil {
		t.Fatal(err)
	}
	if bodies[1]["provider"] != "anthropic" || bodies[1]["teacher_system_prompt"] != system {
		t.Fatalf("unexpected request body %v", bodies[1])
	}
}

func TestTaskManager_DiscoverAgentTools_BackendError(t *testing.T) {
	hc := newTestClient(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		json.NewEncoder(w).Encode(map[string]any{"success": false, "error": "Connected, but no tools."})
	}))
	tm := &TaskManager{client: hc, clientID: defaultClientID}

	found, err := tm.DiscoverAgentTools(context.Background(), DiscoverAgentToolsParams{Type: ToolSourceSwagger, URL: "https://api/openapi.json"})
	if err != nil {
		t.Fatal(err)
	}
	if found.Success || found.Error != "Connected, but no tools." || len(found.Tools) != 0 {
		t.Fatalf("unexpected response %+v", found)
	}
}

func TestTaskManager_BuildToolSource(t *testing.T) {
	calls := 0
	hc := newTestClient(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		calls++
		json.NewEncoder(w).Encode(discovered)
	}))
	tm := &TaskManager{client: hc, clientID: defaultClientID}
	ctx := context.Background()

	src, err := tm.BuildToolSource(ctx, ToolSourceParams{Type: ToolSourceMCP, URL: mcpURL, Tools: []string{"find_hotel"}})
	if err != nil {
		t.Fatal(err)
	}
	if len(src.ID) != 32 || src.Type != "mcp" || src.DiscoveryURL != mcpURL || !src.UseSameMCPForExecution {
		t.Fatalf("unexpected source %+v", src)
	}
	if len(src.Tools) != 2 || len(src.SelectedTools) != 1 || src.SelectedTools[0] != "find_hotel" {
		t.Fatalf("unexpected tools %+v / %v", src.Tools, src.SelectedTools)
	}

	withExec, err := tm.BuildToolSource(ctx, ToolSourceParams{Type: ToolSourceMCP, URL: mcpURL, ExecutionURL: "https://exec/mcp"})
	if err != nil {
		t.Fatal(err)
	}
	if withExec.UseSameMCPForExecution || withExec.ExecutionURL != "https://exec/mcp" || len(withExec.SelectedTools) != 0 {
		t.Fatalf("unexpected source %+v", withExec)
	}

	if _, err := tm.BuildToolSource(ctx, ToolSourceParams{Type: ToolSourceMCP, URL: mcpURL, Tools: []string{"cancel_hotel"}}); err == nil || !strings.Contains(err.Error(), "exposes no tool named cancel_hotel") {
		t.Fatalf("expected unknown-tool error, got %v", err)
	}
	if _, err := tm.BuildToolSource(ctx, ToolSourceParams{Type: ToolSourceMCP}); err == nil || !strings.Contains(err.Error(), "needs URL") {
		t.Fatalf("expected missing URL error, got %v", err)
	}
	if _, err := tm.BuildToolSource(ctx, ToolSourceParams{Type: "ftp", URL: mcpURL}); err == nil {
		t.Fatal("expected unknown type error")
	}

	before := calls
	manual, err := tm.BuildToolSource(ctx, ToolSourceParams{Type: ToolSourceManual, ToolsJSON: `[{"name":"ping"}]`, ExecutionURL: "https://exec"})
	if err != nil {
		t.Fatal(err)
	}
	if calls != before {
		t.Fatal("manual sources must not call discovery")
	}
	if manual.UseSameMCPForExecution || manual.ToolsJSON == "" || len(manual.Tools) != 0 {
		t.Fatalf("unexpected manual source %+v", manual)
	}
	if _, err := tm.BuildToolSource(ctx, ToolSourceParams{Type: ToolSourceManual, ExecutionURL: "https://exec"}); err == nil || !strings.Contains(err.Error(), "ToolsJSON") {
		t.Fatalf("expected ToolsJSON error, got %v", err)
	}
	if _, err := tm.BuildToolSource(ctx, ToolSourceParams{Type: ToolSourceManual, ToolsJSON: "[]"}); err == nil || !strings.Contains(err.Error(), "ExecutionURL") {
		t.Fatalf("expected ExecutionURL error, got %v", err)
	}
}

func TestTaskManager_BuildToolSource_FailedDiscovery(t *testing.T) {
	hc := newTestClient(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		json.NewEncoder(w).Encode(map[string]any{"success": false, "error": "Connection refused"})
	}))
	tm := &TaskManager{client: hc, clientID: defaultClientID}

	_, err := tm.BuildToolSource(context.Background(), ToolSourceParams{Type: ToolSourceMCP, URL: mcpURL})
	if err == nil || err.Error() != "Connection refused" {
		t.Fatalf("expected discovery error, got %v", err)
	}
}

func TestTaskManager_Create_SendsAgenticFields(t *testing.T) {
	var sent map[string]any
	hc := newTestClient(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/name-limits":
			http.NotFound(w, r)
		case "/create_llm_usecase":
			json.NewDecoder(r.Body).Decode(&sent)
			json.NewEncoder(w).Encode(map[string]any{"success": true, "created_usecases": []string{"id"}})
		default:
			t.Errorf("unexpected path %s", r.URL.Path)
		}
	}))
	tm := &TaskManager{client: hc, clientID: defaultClientID}

	src := ToolSource{ID: "s1", Type: ToolSourceMCP, DiscoveryURL: mcpURL, UseSameMCPForExecution: true,
		Tools: []DiscoveredTool{{Name: "find_hotel"}}, SelectedTools: []string{"find_hotel"}}
	_, err := tm.Create(context.Background(), "Agents", []TaskCreate{{
		TaskName: "hotel-agent", TaskType: "SummarizationResponse", TaskGoal: "Book hotels",
		AutonomyLevel: 3, AgentConfig: &AgentConfig{ToolSources: []ToolSource{src}},
	}}, "")
	if err != nil {
		t.Fatal(err)
	}
	task := sent["tasks"].([]any)[0].(map[string]any)
	if task["autonomy_level"] != float64(3) {
		t.Fatalf("autonomy_level = %v", task["autonomy_level"])
	}
	sources := task["agent_config"].(map[string]any)["tool_sources"].([]any)
	first := sources[0].(map[string]any)
	if first["discovery_url"] != mcpURL || first["selected_tools"].([]any)[0] != "find_hotel" {
		t.Fatalf("unexpected tool source %v", first)
	}

	// A plain task sends no agentic fields at all.
	_, err = tm.Create(context.Background(), "Agents", []TaskCreate{{TaskName: "plain", TaskType: "ClassificationResponse"}}, "")
	if err != nil {
		t.Fatal(err)
	}
	plain := sent["tasks"].([]any)[0].(map[string]any)
	if _, ok := plain["autonomy_level"]; ok {
		t.Fatal("autonomy_level must be omitted when zero")
	}
	if _, ok := plain["agent_config"]; ok {
		t.Fatal("agent_config must be omitted when nil")
	}
}

func TestTaskManager_Create_RefusesToolSourcesWithoutAgenticLevel(t *testing.T) {
	hc := newTestClient(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/create_llm_usecase" {
			t.Error("create must not be sent")
		}
		http.NotFound(w, r)
	}))
	tm := &TaskManager{client: hc, clientID: defaultClientID}

	_, err := tm.Create(context.Background(), "Agents", []TaskCreate{{
		TaskName: "t", TaskType: "SummarizationResponse",
		AgentConfig: &AgentConfig{ToolSources: []ToolSource{{ID: "s", Type: ToolSourceManual, ToolsJSON: "[]", ExecutionURL: "https://x"}}},
	}}, "")
	if !errors.Is(err, ErrNotAgentic) {
		t.Fatalf("expected ErrNotAgentic, got %v", err)
	}
}

func TestTaskManager_Edit_AgenticFields(t *testing.T) {
	var sent map[string]any
	storedLevel := 3
	hc := newTestClient(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/llm_usecase_info":
			json.NewEncoder(w).Encode(agenticUsecase(storedLevel))
		case "/update_llm_usecase":
			json.NewDecoder(r.Body).Decode(&sent)
			json.NewEncoder(w).Encode(map[string]any{"success": true})
		case "/name-limits":
			http.NotFound(w, r)
		default:
			t.Errorf("unexpected path %s", r.URL.Path)
		}
	}))
	tm := &TaskManager{client: hc, clientID: defaultClientID}
	ctx := context.Background()

	goal := "New goal"
	if _, err := tm.Edit(ctx, agenticTaskID, EditParams{TaskGoal: &goal}); err != nil {
		t.Fatal(err)
	}
	if _, ok := sent["autonomy_level"]; ok {
		t.Fatal("autonomy_level must not be sent when unset")
	}
	if _, ok := sent["agent_config"]; ok {
		t.Fatal("agent_config must not be sent when unset")
	}

	level := 4
	cfg := &AgentConfig{ToolSources: []ToolSource{{ID: "s2", Type: ToolSourceManual, ToolsJSON: `[{"name":"ping"}]`, ExecutionURL: "https://x"}}}
	if _, err := tm.Edit(ctx, agenticTaskID, EditParams{AutonomyLevel: &level, AgentConfig: cfg}); err != nil {
		t.Fatal(err)
	}
	if sent["autonomy_level"] != float64(4) || sent["usecase_id"] != agenticTaskID {
		t.Fatalf("unexpected payload %v", sent)
	}
	if sources := sent["agent_config"].(map[string]any)["tool_sources"].([]any); sources[0].(map[string]any)["id"] != "s2" {
		t.Fatalf("unexpected agent_config %v", sent["agent_config"])
	}

	// Stored level is agentic: a config alone is fine.
	if _, err := tm.Edit(ctx, agenticTaskID, EditParams{AgentConfig: &AgentConfig{}}); err != nil {
		t.Fatal(err)
	}

	// Stored level is not agentic: tool sources are refused before the update.
	storedLevel = 1
	sent = nil
	_, err := tm.Edit(ctx, agenticTaskID, EditParams{AgentConfig: cfg})
	if !errors.Is(err, ErrNotAgentic) {
		t.Fatalf("expected ErrNotAgentic, got %v", err)
	}
	if sent != nil {
		t.Fatal("update must not be sent")
	}
}

func TestAssetsManager_UploadDataset_TrajectoryMapping(t *testing.T) {
	storage := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		io.Copy(io.Discard, r.Body)
	}))
	defer storage.Close()

	var completeForm map[string][]string
	backend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		r.ParseForm()
		switch r.URL.Path {
		case "/create-dataset-upload-url":
			json.NewEncoder(w).Encode(map[string]string{
				"upload_url": storage.URL + "/k", "object_key": "k", "status_id": "s", "content_type": "application/json",
			})
		case "/complete-dataset-upload":
			completeForm = r.PostForm
			json.NewEncoder(w).Encode(map[string]string{"status": "processing", "status_id": "s"})
		default:
			t.Errorf("unexpected path %s", r.URL.Path)
		}
	}))
	defer backend.Close()

	file := filepath.Join(t.TempDir(), "trajectories.json")
	if err := os.WriteFile(file, []byte(`[{"prompt":"hi","answer":"hello","conversation":[]}]`), 0o600); err != nil {
		t.Fatal(err)
	}
	hc, _ := httpclient.New(backend.URL)
	am := &AssetsManager{client: hc, clientID: defaultClientID}

	_, err := am.UploadDataset(context.Background(), UploadDatasetParams{
		FilePath: file, TaskType: "SummarizationResponse", TaskID: agenticTaskID,
		ExampleColumnName: "prompt", LabelColumnName: "answer",
		Config: &DatasetConfig{TrajectoryMapping: &TrajectoryMapping{
			ColumnName: "conversation", RoleKey: "speaker", ToolCallKey: "tool_call", ToolCallNameKey: "name",
			RoleMapping: map[string]string{"customer": "user", "agent": "assistant"},
		}},
	})
	if err != nil {
		t.Fatal(err)
	}
	for field, want := range map[string]string{
		"trajectory_column_name": "conversation", "trajectory_role_key": "speaker", "trajectory_content_key": "content",
		"trajectory_tool_call_key": "tool_call", "trajectory_tool_call_name_key": "name", "trajectory_tool_call_arguments_key": "",
	} {
		if got := completeForm[field]; len(got) != 1 || got[0] != want {
			t.Errorf("complete %s = %v, want %q", field, got, want)
		}
	}
	var roleMapping map[string]string
	json.Unmarshal([]byte(completeForm["trajectory_role_mapping"][0]), &roleMapping)
	if roleMapping["customer"] != "user" || roleMapping["agent"] != "assistant" {
		t.Errorf("trajectory_role_mapping = %v", completeForm["trajectory_role_mapping"])
	}

	// Without a mapping no trajectory field is sent.
	completeForm = nil
	if _, err := am.UploadDataset(context.Background(), UploadDatasetParams{
		FilePath: file, TaskType: "ClassificationResponse", ExampleColumnName: "prompt", LabelColumnName: "answer",
	}); err != nil {
		t.Fatal(err)
	}
	for field := range completeForm {
		if strings.HasPrefix(field, "trajectory_") {
			t.Errorf("unexpected trajectory field %s", field)
		}
	}
}

func TestAssetsManager_DownloadDataset(t *testing.T) {
	records := []map[string]any{{
		"_id": "r1", "example": "Book me a hotel", "labels": "Done",
		"trajectory": []map[string]any{
			{"role": "user", "content": "Book me a hotel"},
			{"role": "assistant", "content": "", "tool_call": map[string]any{"name": "find_hotel"}},
			{"role": "assistant", "content": "Done"},
		},
	}}
	var sent map[string]any
	hc := newTestClient(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/download-dataset" {
			t.Errorf("unexpected path %s", r.URL.Path)
		}
		json.NewDecoder(r.Body).Decode(&sent)
		if sent["format"] == "csv" {
			w.Header().Set("Content-Type", "text/csv")
			io.WriteString(w, "example,labels\nhi,a\n")
			return
		}
		w.Header().Set("Content-Disposition", `attachment; filename="ds.json"`)
		json.NewEncoder(w).Encode(records)
	}))
	am := &AssetsManager{client: hc, clientID: defaultClientID}
	ctx := context.Background()

	got, err := am.DownloadDatasetRecords(ctx, DownloadDatasetParams{TaskID: agenticTaskID})
	if err != nil {
		t.Fatal(err)
	}
	if len(got) != 1 || got[0]["example"] != "Book me a hotel" {
		t.Fatalf("unexpected records %v", got)
	}
	trajectory := got[0]["trajectory"].([]any)
	if len(trajectory) != 3 || trajectory[1].(map[string]any)["tool_call"].(map[string]any)["name"] != "find_hotel" {
		t.Fatalf("trajectory not preserved: %v", trajectory)
	}
	if sent["llm_usecase_id"] != agenticTaskID || sent["client_id"] != defaultClientID || sent["format"] != "json" || sent["is_benchmark"] != false {
		t.Fatalf("unexpected payload %v", sent)
	}
	if _, ok := sent["dataset_name"]; ok {
		t.Fatal("dataset_name must be omitted when empty")
	}

	sent = nil // the decoder merges into an existing map
	raw, err := am.DownloadDataset(ctx, DownloadDatasetParams{
		DatasetName: "multiwoz_test", IsBenchmark: true, Format: "csv", TaskType: "SummarizationResponse",
		ExtraColumns: []string{"data_creation_type", TrajectoryColumn}, Filters: map[string]any{"is_validated": true},
	})
	if err != nil {
		t.Fatal(err)
	}
	if string(raw) != "example,labels\nhi,a\n" {
		t.Fatalf("unexpected csv %q", raw)
	}
	if _, ok := sent["llm_usecase_id"]; ok {
		t.Fatal("llm_usecase_id must be omitted when empty")
	}
	if sent["dataset_name"] != "multiwoz_test" || sent["is_benchmark"] != true || sent["task_type"] != "SummarizationResponse" {
		t.Fatalf("unexpected payload %v", sent)
	}
	if cols := sent["extra_columns"].([]any); len(cols) != 2 || cols[1] != "trajectory" {
		t.Fatalf("extra_columns = %v", sent["extra_columns"])
	}
	if sent["filters"].(map[string]any)["is_validated"] != true {
		t.Fatalf("filters = %v", sent["filters"])
	}

	if _, err := am.DownloadDataset(ctx, DownloadDatasetParams{}); err == nil {
		t.Fatal("expected error without TaskID or DatasetName")
	}
	if _, err := am.DownloadDataset(ctx, DownloadDatasetParams{TaskID: agenticTaskID, Format: "parquet"}); err == nil {
		t.Fatal("expected invalid format error")
	}
}

func TestModelMetrics_AgenticMetrics(t *testing.T) {
	payload := map[string]any{
		"success":  true,
		"versions": []float64{1},
		"all_metrics": map[string]any{
			"agentic_metrics": map[string]any{
				"student": map[string]any{
					"tool_coverage": 0.94, "successful": 47, "total": 50,
					"turn_count": map[string]any{"avg": 6.2, "max": 11, "min": 2},
					"tool_calls": map[string]any{"avg": 3.1, "max": 7, "min": 0},
				},
				"teacher": nil,
			},
		},
	}
	hc := newTestClient(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		json.NewEncoder(w).Encode(payload)
	}))
	mm := &ModelManager{client: hc, clientID: defaultClientID}

	metrics, err := mm.GetMetrics(context.Background(), GetMetricsParams{TaskID: agenticTaskID})
	if err != nil {
		t.Fatal(err)
	}
	agentic := metrics.AgenticMetrics()
	if agentic == nil || agentic.Student == nil || agentic.Teacher != nil {
		t.Fatalf("unexpected agentic metrics %+v", agentic)
	}
	if *agentic.Student.ToolCoverage != 0.94 || agentic.Student.Successful != 47 || agentic.Student.Total != 50 {
		t.Fatalf("unexpected student summary %+v", agentic.Student)
	}
	if *agentic.Student.TurnCount.Avg != 6.2 || *agentic.Student.ToolCalls.Max != 7 {
		t.Fatalf("unexpected stats %+v", agentic.Student)
	}
	if _, ok := metrics.AllMetrics["agentic_metrics"]; !ok {
		t.Fatal("raw payload must stay in AllMetrics")
	}

	for name, all := range map[string]map[string]any{
		"missing":    {},
		"null":       {"agentic_metrics": nil},
		"both sides": {"agentic_metrics": map[string]any{"student": nil, "teacher": nil}},
	} {
		if (&ModelMetrics{AllMetrics: all}).AgenticMetrics() != nil {
			t.Errorf("%s: expected nil agentic metrics", name)
		}
	}
	var nilMetrics *ModelMetrics
	if nilMetrics.AgenticMetrics() != nil {
		t.Fatal("nil receiver must return nil")
	}
}
