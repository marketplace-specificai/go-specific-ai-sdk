package specificai

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"

	"github.com/marketplace-specificai/go-specific-ai-sdk/harness"
	"github.com/marketplace-specificai/go-specific-ai-sdk/inference"
)

func TestNewClient_RequiresConfig(t *testing.T) {
	t.Setenv("SPECIFIC_AI_BASE_URL", "")
	t.Setenv("SPECIFIC_AI_API_KEY", "")
	_, err := NewClient()
	if err == nil {
		t.Fatal("expected error when no config provided")
	}
}

func TestNewClient_TraceRequiresBaseURL(t *testing.T) {
	t.Setenv("SPECIFIC_AI_BASE_URL", "")
	t.Setenv("SPECIFIC_AI_API_KEY", "")
	_, err := NewClient(WithInferenceURL("http://triton:8000"), WithTrace(true))
	if err == nil {
		t.Fatal("expected error when trace=true without base URL")
	}
}

func TestNewClient_PlatformMode(t *testing.T) {
	client, err := NewClient(
		WithBaseURL("http://localhost:8000"),
		WithAPIKey("sk_test"),
	)
	if err != nil {
		t.Fatal(err)
	}
	defer client.Close()

	if client.Tasks == nil {
		t.Fatal("expected Tasks manager to be initialized")
	}
	if client.Assets == nil {
		t.Fatal("expected Assets manager to be initialized")
	}
	if client.Trainings == nil {
		t.Fatal("expected Trainings manager to be initialized")
	}
	if client.Models == nil {
		t.Fatal("expected Models manager to be initialized")
	}
	if client.HuggingFace == nil {
		t.Fatal("expected HuggingFace manager to be initialized")
	}
}

func TestNewClient_InferenceMode(t *testing.T) {
	t.Setenv("SPECIFIC_AI_BASE_URL", "")
	t.Setenv("SPECIFIC_AI_API_KEY", "")
	client, err := NewClient(WithInferenceURL("http://triton:8000"))
	if err != nil {
		t.Fatal(err)
	}
	defer client.Close()

	if client.inference == nil {
		t.Fatal("expected inference client to be initialized")
	}
	if client.Tasks != nil {
		t.Fatal("expected Tasks to be nil in inference-only mode")
	}
}

// tritonHandler serves a minimal Triton classification response and records the
// path it was asked for, so tests can assert which base URL was used.
// tracingGateway answers inference like Triton and records the trace records it receives.
func tracingGateway(t *testing.T, traces *[]map[string]any) *httptest.Server {
	t.Helper()
	var gotPath string
	infer := tritonHandler(t, &gotPath)
	var mu sync.Mutex
	return httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/public/api/collect_raw_data" {
			infer(w, r)
			return
		}
		var record map[string]any
		json.NewDecoder(r.Body).Decode(&record)
		mu.Lock()
		*traces = append(*traces, record)
		mu.Unlock()
	}))
}

func newTracedGatewayClient(t *testing.T, url string) *Client {
	t.Helper()
	t.Setenv("SPECIFIC_AI_BASE_URL", "")
	t.Setenv("SPECIFIC_AI_API_KEY", "")
	client, err := NewClient(WithBaseURL(url), WithWorkspaceID("ws1"), WithTrace(true))
	if err != nil {
		t.Fatal(err)
	}
	return client
}

func TestCreate_ModelIDWithTaskNameIsTraced(t *testing.T) {
	var traces []map[string]any
	srv := tracingGateway(t, &traces)
	defer srv.Close()
	client := newTracedGatewayClient(t, srv.URL)

	if _, err := client.Create(context.Background(), "the prompt", "my_task", "my_project", "uc1.v1"); err != nil {
		t.Fatal(err)
	}
	client.Close() // flushes pending records synchronously

	if len(traces) != 1 || traces[0]["usecase_name"] != "my_task" || traces[0]["usecase_group"] != "my_project" {
		t.Fatalf("expected one trace for my_task in my_project, got %v", traces)
	}
}

func TestCreateByModelID_SendsNoTrace(t *testing.T) {
	var traces []map[string]any
	srv := tracingGateway(t, &traces)
	defer srv.Close()
	client := newTracedGatewayClient(t, srv.URL)

	resp, err := client.CreateByModelID(context.Background(), "the prompt", "uc1.v1")
	if err != nil || resp == nil {
		t.Fatalf("expected the model's answer, got %v, %v", resp, err)
	}
	client.Close()

	if len(traces) != 0 {
		t.Fatalf("expected no trace for a modelID call without a task name, got %v", traces)
	}
}

func tritonHandler(t *testing.T, gotPath *string) http.HandlerFunc {
	t.Helper()
	return func(w http.ResponseWriter, r *http.Request) {
		*gotPath = r.URL.Path
		result, err := json.Marshal(map[string]any{
			"task_type":   "ClassificationResponse",
			"labels":      []string{"Positive"},
			"confidences": map[string]float64{"Positive": 1},
		})
		if err != nil {
			t.Errorf("marshal model result: %v", err)
			return
		}
		json.NewEncoder(w).Encode(map[string]any{
			"outputs": []map[string]any{
				{"name": "result", "data": []string{string(result)}},
				{"name": "raw_logits", "data": []float64{0.5}},
			},
		})
	}
}

func TestWithInferenceURL(t *testing.T) {
	t.Setenv("SPECIFIC_AI_BASE_URL", "")
	t.Setenv("SPECIFIC_AI_API_KEY", "")

	var gotPath string
	srv := httptest.NewServer(tritonHandler(t, &gotPath))
	defer srv.Close()

	client, err := NewClient(WithInferenceURL(srv.URL))
	if err != nil {
		t.Fatal(err)
	}
	defer client.Close()

	resp, err := client.Create(context.Background(), "the prompt", "my_task", "my_project", "")
	if err != nil {
		t.Fatal(err)
	}

	classification, ok := resp.(*inference.ClassificationResponse)
	if !ok {
		t.Fatalf("expected *inference.ClassificationResponse, got %T", resp)
	}
	if len(classification.Labels) != 1 || classification.Labels[0] != "Positive" {
		t.Fatalf("expected labels=[Positive], got %v", classification.Labels)
	}
	if want := "/v2/models/model_my_project_my_task/infer"; gotPath != want {
		t.Fatalf("expected the inference URL to be used verbatim (%s), got %s", want, gotPath)
	}
}

func TestWithInferenceURL_UnsetReturnsError(t *testing.T) {
	t.Setenv("SPECIFIC_AI_BASE_URL", "")
	t.Setenv("SPECIFIC_AI_API_KEY", "")

	// Without WithInferenceURL or WithBaseURL, NewClient must fail.
	_, err := NewClient()
	if err == nil {
		t.Fatal("expected error when no config provided")
	}
}

func TestCreate_VersionNotInTritonPath(t *testing.T) {
	// Version is encoded in model_id (e.g. "usecase.v3"), not in the Triton path.
	// Direct Triton mode: path is /v2/models/{model_name}/infer with no /versions/ segment.
	t.Setenv("SPECIFIC_AI_BASE_URL", "")
	t.Setenv("SPECIFIC_AI_API_KEY", "")

	var gotPath string
	srv := httptest.NewServer(tritonHandler(t, &gotPath))
	defer srv.Close()

	client, err := NewClient(WithInferenceURL(srv.URL))
	if err != nil {
		t.Fatal(err)
	}
	defer client.Close()

	if _, err := client.Create(context.Background(), "the prompt", "my_task", "my_project", ""); err != nil {
		t.Fatal(err)
	}

	if want := "/v2/models/model_my_project_my_task/infer"; gotPath != want {
		t.Fatalf("expected Triton path %s, got %s", want, gotPath)
	}
	if strings.Contains(gotPath, "/versions/") {
		t.Fatalf("version must not appear in the Triton path: %s", gotPath)
	}
}

func TestCreate_DifferentVersionsOnSameClient(t *testing.T) {
	t.Setenv("SPECIFIC_AI_BASE_URL", "")
	t.Setenv("SPECIFIC_AI_API_KEY", "")

	var gotPath string
	srv := httptest.NewServer(tritonHandler(t, &gotPath))
	defer srv.Close()

	client, err := NewClient(WithInferenceURL(srv.URL))
	if err != nil {
		t.Fatal(err)
	}
	defer client.Close()

	if _, err := client.Create(context.Background(), "v1", "my_task", "my_project", ""); err != nil {
		t.Fatal(err)
	}
	if want := "/v2/models/model_my_project_my_task/infer"; gotPath != want {
		t.Fatalf("expected version 1 path %s, got %s", want, gotPath)
	}
	if strings.Contains(gotPath, "/versions/") {
		t.Fatalf("version must not appear in the Triton path: %s", gotPath)
	}

	if _, err := client.Create(context.Background(), "v2", "my_task", "my_project", ""); err != nil {
		t.Fatal(err)
	}
	if want := "/v2/models/model_my_project_my_task/infer"; gotPath != want {
		t.Fatalf("expected version 2 path %s, got %s", want, gotPath)
	}
}

func TestNewClient_CombinedMode(t *testing.T) {
	client, err := NewClient(
		WithBaseURL("http://localhost:8000"),
		WithAPIKey("sk_test"),
		WithInferenceURL("http://triton:8000"),
		WithTrace(true),
	)
	if err != nil {
		t.Fatal(err)
	}
	defer client.Close()

	if client.Tasks == nil {
		t.Fatal("expected Tasks manager in combined mode")
	}
	if client.inference == nil {
		t.Fatal("expected inference client in combined mode")
	}
	if client.tracer == nil {
		t.Fatal("expected tracer in combined mode")
	}
}

func TestNewClient_TracerCreatedWithoutTrace(t *testing.T) {
	t.Setenv("SPECIFIC_AI_BASE_URL", "")
	t.Setenv("SPECIFIC_AI_API_KEY", "")
	// Log must work without WithTrace, so the tracer is created whenever a
	// base URL is configured.
	client, err := NewClient(WithBaseURL("http://localhost:8000"))
	if err != nil {
		t.Fatal(err)
	}
	defer client.Close()

	if client.tracer == nil {
		t.Fatal("expected tracer to be initialized when base URL is set, even without trace")
	}
	if client.trace {
		t.Fatal("expected auto-trace to remain disabled when WithTrace was not passed")
	}
}

func TestLog_RequiresBaseURL(t *testing.T) {
	t.Setenv("SPECIFIC_AI_BASE_URL", "")
	t.Setenv("SPECIFIC_AI_API_KEY", "")
	client, err := NewClient(WithInferenceURL("http://triton:8000"))
	if err != nil {
		t.Fatal(err)
	}
	defer client.Close()

	if err := client.LogClassification(context.Background(), "p", []string{"x"}, "task", "proj"); err == nil {
		t.Fatal("expected error when logging without a base URL")
	}
}

func TestLogClassification_PostsExternalRecord(t *testing.T) {
	t.Setenv("SPECIFIC_AI_BASE_URL", "")
	t.Setenv("SPECIFIC_AI_API_KEY", "")

	var body map[string]any
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/public/api/collect_raw_data" {
			t.Errorf("unexpected path: %s", r.URL.Path)
		}
		json.NewDecoder(r.Body).Decode(&body)
		w.WriteHeader(200)
	}))
	defer srv.Close()

	client, err := NewClient(WithBaseURL(srv.URL))
	if err != nil {
		t.Fatal(err)
	}

	if err := client.LogClassification(
		context.Background(),
		"the prompt",
		[]string{"Negative"},
		"my_task",
		"my_project",
		WithMultilabel(),
		WithModelName("my-external-model"),
	); err != nil {
		t.Fatal(err)
	}
	// Close flushes pending records synchronously.
	client.Close()

	if body["is_from_optune_model"] != false {
		t.Fatalf("expected is_from_optune_model=false, got %v", body["is_from_optune_model"])
	}
	if body["modelname"] != "my-external-model" {
		t.Fatalf("expected modelname=my-external-model, got %v", body["modelname"])
	}
	if body["prompt"] != "the prompt" {
		t.Fatalf("expected prompt='the prompt', got %v", body["prompt"])
	}
	if body["usecase_name"] != "my_task" {
		t.Fatalf("expected usecase_name=my_task, got %v", body["usecase_name"])
	}
	if body["usecase_group"] != "my_project" {
		t.Fatalf("expected usecase_group=my_project, got %v", body["usecase_group"])
	}
	if body["task_type"] != "ClassificationResponse" {
		t.Fatalf("expected task_type=ClassificationResponse, got %v", body["task_type"])
	}
	if body["is_multilabel"] != true {
		t.Fatalf("expected is_multilabel=true, got %v", body["is_multilabel"])
	}
	resp, ok := body["response"].(map[string]any)
	if !ok {
		t.Fatalf("expected structured response object, got %T", body["response"])
	}
	labels, ok := resp["labels"].([]any)
	if !ok || len(labels) != 1 || labels[0] != "Negative" {
		t.Fatalf("expected labels=[Negative], got %v", resp["labels"])
	}
}

func TestLogClassification_ExampleOnly(t *testing.T) {
	t.Setenv("SPECIFIC_AI_BASE_URL", "")
	t.Setenv("SPECIFIC_AI_API_KEY", "")

	var body map[string]any
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		json.NewDecoder(r.Body).Decode(&body)
		w.WriteHeader(200)
	}))
	defer srv.Close()

	client, err := NewClient(WithBaseURL(srv.URL))
	if err != nil {
		t.Fatal(err)
	}

	// nil labels => example-only log (no response). Options omitted => defaults.
	if err := client.LogClassification(context.Background(), "p", nil, "my_task", ""); err != nil {
		t.Fatal(err)
	}
	client.Close()

	if got, exists := body["response"]; exists && got != nil {
		t.Fatalf("expected nil response for example-only log, got %v", got)
	}
}

func TestLogSummarization_PostsGenerationResponse(t *testing.T) {
	t.Setenv("SPECIFIC_AI_BASE_URL", "")
	t.Setenv("SPECIFIC_AI_API_KEY", "")

	var body map[string]any
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		json.NewDecoder(r.Body).Decode(&body)
		w.WriteHeader(200)
	}))
	defer srv.Close()

	client, err := NewClient(WithBaseURL(srv.URL))
	if err != nil {
		t.Fatal(err)
	}

	if err := client.LogSummarization(context.Background(), "p", "a short summary", "my_task", ""); err != nil {
		t.Fatal(err)
	}
	client.Close()

	if body["task_type"] != "Summarization" {
		t.Fatalf("expected task_type=Summarization, got %v", body["task_type"])
	}
	resp, ok := body["response"].(map[string]any)
	if !ok || resp["response"] != "a short summary" {
		t.Fatalf("expected generation response, got %v", body["response"])
	}
}

func TestLogClassification_DefaultsModelAndProject(t *testing.T) {
	t.Setenv("SPECIFIC_AI_BASE_URL", "")
	t.Setenv("SPECIFIC_AI_API_KEY", "")

	var body map[string]any
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		json.NewDecoder(r.Body).Decode(&body)
		w.WriteHeader(200)
	}))
	defer srv.Close()

	client, err := NewClient(WithBaseURL(srv.URL))
	if err != nil {
		t.Fatal(err)
	}

	if err := client.LogClassification(context.Background(), "p", []string{"x"}, "my_task", ""); err != nil {
		t.Fatal(err)
	}
	client.Close()

	if body["usecase_group"] != "default" {
		t.Fatalf("expected usecase_group=default, got %v", body["usecase_group"])
	}
	// modelName was omitted, so it must be left null (field omitted from JSON).
	if got, exists := body["modelname"]; exists && got != nil {
		t.Fatalf("expected modelname to be null/omitted by default, got %v", got)
	}
	// isMultilabel was omitted, so it must default to false.
	if body["is_multilabel"] != false {
		t.Fatalf("expected is_multilabel=false by default, got %v", body["is_multilabel"])
	}
}

func TestNewClient_EnvFallback(t *testing.T) {
	t.Setenv("SPECIFIC_AI_BASE_URL", "http://env-host:8000")
	t.Setenv("SPECIFIC_AI_API_KEY", "sk_env_key")

	client, err := NewClient()
	if err != nil {
		t.Fatal(err)
	}
	defer client.Close()

	if client.Tasks == nil {
		t.Fatal("expected platform mode from env vars")
	}
}

func TestBaseURL_WithoutWorkspaceIDReturnsError(t *testing.T) {
	t.Setenv("SPECIFIC_AI_BASE_URL", "")
	t.Setenv("SPECIFIC_AI_API_KEY", "")

	var gotPath string
	srv := httptest.NewServer(tritonHandler(t, &gotPath))
	defer srv.Close()

	client, err := NewClient(WithBaseURL(srv.URL))
	if err != nil {
		t.Fatal(err)
	}
	defer client.Close()

	_, err = client.Create(context.Background(), "the prompt", "my_task", "my_project", "")
	if err == nil {
		t.Fatal("expected error when baseURL is set but workspaceID is missing")
	}
	if !strings.Contains(err.Error(), "no inference target") {
		t.Fatalf("error does not mention missing inference target: %v", err)
	}
}

func TestBaseURL_WithWorkspaceIDAndModelIDRoutesToGateway(t *testing.T) {
	// Mode 2: modelID passed per-call (not at constructor time).
	t.Setenv("SPECIFIC_AI_BASE_URL", "")
	t.Setenv("SPECIFIC_AI_API_KEY", "")

	const workspaceID = "507f1f77bcf86cd799439011"
	const modelID = "507f1f77bcf86cd799439011.v1"

	var gotPath string
	srv := httptest.NewServer(tritonHandler(t, &gotPath))
	defer srv.Close()

	client, err := NewClient(WithBaseURL(srv.URL), WithWorkspaceID(workspaceID))
	if err != nil {
		t.Fatal(err)
	}
	defer client.Close()

	if _, err := client.CreateByModelID(context.Background(), "the prompt", modelID); err != nil {
		t.Fatal(err)
	}

	// Mode 2: clients POST to /{workspace_id}/models/{model_id}/infer.
	// The gateway resolves the Triton model internally - no model name in the client URL.
	if want := "/" + workspaceID + "/models/" + modelID + "/infer"; gotPath != want {
		t.Fatalf("expected path %s, got %s", want, gotPath)
	}
}

func TestClientHarnessUsesClientCredentials(t *testing.T) {
	var auth []string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		auth = append(auth, r.Header.Get("Authorization"))
		w.Header().Set("Content-Type", "application/json")
		switch r.URL.Path {
		case "/public/inference-endpoint/tid":
			_ = json.NewEncoder(w).Encode(map[string]string{"model_id": "tid.v1", "model_url": "http://" + r.Host + "/m/v1/chat/completions"})
		case "/public/harness-contract/tid":
			_, _ = w.Write([]byte(`{"system_prompt": "p"}`))
		default:
			w.WriteHeader(http.StatusNotFound)
		}
	}))
	defer srv.Close()
	client, err := NewClient(WithBaseURL(srv.URL), WithAPIKey("sk-1"))
	if err != nil {
		t.Fatal(err)
	}
	h, err := client.Harness(context.Background(), harness.WithTaskID("tid"))
	if err != nil {
		t.Fatal(err)
	}
	if h.Contract().SystemPrompt != "p" || len(auth) != 2 || auth[0] != "Bearer sk-1" || auth[1] != "Bearer sk-1" {
		t.Errorf("contract = %+v, auth = %v", h.Contract(), auth)
	}
}
