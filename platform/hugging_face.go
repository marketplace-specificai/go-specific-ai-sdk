package platform

// Hugging Face Hub integration: the caller's connection, dataset browsing, and exporting a task's
// data. Importing a Hub dataset into a task stays on AssetsManager (UploadHuggingFaceDataset and the
// GetHuggingFaceDataset* helpers, followed by GetUploadStatus).
//
// The token itself is connected, re-checked and removed only in the web app (Settings > Hugging
// Face, signed-in session). An API key cannot set or read it: the platform never returns the token,
// and an API key must not be able to replace the account's secrets. Connection reports what is stored.

import (
	"context"
	"errors"
	"fmt"
	"net/url"
	"strconv"
	"time"

	"github.com/marketplace-specificai/go-specific-ai-sdk/internal/httpclient"
)

// Export content kinds (HuggingFaceExportParams.Content).
const (
	HFExportTrain             = "train"
	HFExportBenchmark         = "benchmark"
	HFExportTrainAndBenchmark = "train_and_benchmark"
)

// Export row scopes (HuggingFaceExportParams.RowsScope).
const (
	HFRowsAll         = "all"
	HFRowsCurrentView = "current_view"
)

// Search scopes (SearchDatasets).
const (
	HFScopeMine = "mine"
	HFScopeAll  = "all"
)

// HuggingFaceManager is client.HuggingFace: connection status, Hub dataset search and details,
// and export of a task's data to the Hub.
type HuggingFaceManager struct {
	client   *httpclient.Client
	clientID string
}

// Connection returns the Hugging Face account connected for the API key's user
// (GET /hugging-face/connection). The token is never returned; Status is "not_connected",
// "connected" or "invalid" (stored, but rejected by the Hub on the last check). Connect or replace
// the token under Settings > Hugging Face in the web app.
func (m *HuggingFaceManager) Connection(ctx context.Context) (*HuggingFaceConnection, error) {
	var resp HuggingFaceConnection
	err := m.client.DoJSON(ctx, httpclient.RequestParams{Method: "GET", Path: "/hugging-face/connection"}, &resp)
	return &resp, err
}

// SearchDatasets searches Hub datasets the connected token can see (POST /hugging-face/datasets/search).
// query is search text, or a dataset link / "owner/name" id, which resolves to that dataset alone.
// scope is HFScopeMine (the account and its organizations, the default when empty) or HFScopeAll
// (adds public Hub matches); limit is per namespace group (1-50; 0 means the platform default).
//
// API errors: 412 no token connected, 400 token rejected, 404 a link resolving to nothing the token
// can see, 503 Hub unreachable.
func (m *HuggingFaceManager) SearchDatasets(ctx context.Context, query, scope string, limit int) (*HuggingFaceDatasetSearch, error) {
	if scope == "" {
		scope = HFScopeMine
	}
	if scope != HFScopeMine && scope != HFScopeAll {
		return nil, fmt.Errorf("scope must be %q or %q", HFScopeMine, HFScopeAll)
	}
	payload := map[string]any{"client_id": m.clientID, "query": query, "scope": scope}
	if limit > 0 {
		payload["limit"] = limit
	}
	var resp HuggingFaceDatasetSearch
	err := m.client.DoJSON(ctx, httpclient.RequestParams{
		Method: "POST", Path: "/hugging-face/datasets/search", JSONBody: payload,
	}, &resp)
	return &resp, err
}

// GetDataset describes one Hub dataset before importing it (POST /hugging-face/datasets/details):
// splits with row counts, columns and types, gated status (and whether the account has access), the
// row limit, the mapping saved by Export to Hugging Face when the dataset was published from this
// platform, and earlier imports into the workspace. taskType ("ClassificationResponse", ...) is
// optional and sets TaskSupported.
func (m *HuggingFaceManager) GetDataset(ctx context.Context, datasetID, taskType string) (*HuggingFaceDatasetDetails, error) {
	payload := map[string]any{"client_id": m.clientID, "dataset_id": datasetID}
	if taskType != "" {
		payload["task_type"] = taskType
	}
	var resp HuggingFaceDatasetDetails
	err := m.client.DoJSON(ctx, httpclient.RequestParams{
		Method: "POST", Path: "/hugging-face/datasets/details", JSONBody: payload,
	}, &resp)
	return &resp, err
}

// GetExportOptions returns what an export of taskID may contain (POST /hugging-face/export/options):
// namespaces the token can write to, row counts (all rows and the filters view, train and
// benchmark), exportable columns with PII suspicion, licenses, task categories, and the task's
// active and last export. filters and extraColumns are optional.
func (m *HuggingFaceManager) GetExportOptions(ctx context.Context, taskID string, filters map[string]any, extraColumns []string) (*HuggingFaceExportOptions, error) {
	payload := map[string]any{"client_id": m.clientID, "llm_usecase_id": taskID}
	if len(filters) > 0 {
		payload["filters"] = filters
	}
	if len(extraColumns) > 0 {
		payload["extra_columns"] = extraColumns
	}
	var resp HuggingFaceExportOptions
	err := m.client.DoJSON(ctx, httpclient.RequestParams{
		Method: "POST", Path: "/hugging-face/export/options", JSONBody: payload,
	}, &resp)
	return &resp, err
}

// CheckExportRepo tells whether namespace/name is free, this task's earlier export (an update), or
// taken (POST /hugging-face/export/check-repo). State is "available", "exists_same_task",
// "exists_workspace", "exists_other", "invalid" or "no_write".
func (m *HuggingFaceManager) CheckExportRepo(ctx context.Context, taskID, namespace, name string) (*HuggingFaceExportRepoCheck, error) {
	var resp HuggingFaceExportRepoCheck
	err := m.client.DoJSON(ctx, httpclient.RequestParams{
		Method: "POST", Path: "/hugging-face/export/check-repo",
		JSONBody: map[string]any{
			"client_id":      m.clientID,
			"llm_usecase_id": taskID,
			"namespace":      namespace,
			"name":           name,
		},
	}, &resp)
	return &resp, err
}

// HuggingFaceExportParams describes an export (PreviewExport and Export).
type HuggingFaceExportParams struct {
	// TaskID is the task whose data to export.
	TaskID string
	// Namespace is a Hub account or organization the token can write to (GetExportOptions).
	Namespace string
	// Name is the repository name within the namespace.
	Name string
	// Public publishes a public repository; it needs ApprovalConfirmed. Default (false): private.
	Public bool
	// Content is HFExportTrain (default when empty), HFExportBenchmark or HFExportTrainAndBenchmark
	// (as "train" and "test" splits).
	Content string
	// RowsScope is HFRowsAll (default when empty) or HFRowsCurrentView, the rows matching Filters.
	RowsScope string
	// Filters are the Data Editor filters defining the view; required with HFRowsCurrentView.
	Filters map[string]any
	// ExtraColumns are other Data Editor columns to include.
	ExtraColumns []string
	// ExcludedColumns are columns to leave out, e.g. ones flagged as PII suspects.
	ExcludedColumns []string
	// License is a Hub license id (GetExportOptions().Licenses); default "other" when empty.
	License string
	// TaskCategories are Hub task category ids (GetExportOptions().TaskCategories).
	TaskCategories []string
	// Description is free text for the dataset card.
	Description string
	// ApprovalConfirmed: you have approval to publish this data; required when Public.
	ApprovalConfirmed bool
}

func (p HuggingFaceExportParams) payload(clientID string) (map[string]any, error) {
	content, rowsScope, license := p.Content, p.RowsScope, p.License
	if content == "" {
		content = HFExportTrain
	}
	if rowsScope == "" {
		rowsScope = HFRowsAll
	}
	if license == "" {
		license = "other"
	}
	switch content {
	case HFExportTrain, HFExportBenchmark, HFExportTrainAndBenchmark:
	default:
		return nil, fmt.Errorf("content must be %q, %q or %q", HFExportTrain, HFExportBenchmark, HFExportTrainAndBenchmark)
	}
	switch rowsScope {
	case HFRowsAll, HFRowsCurrentView:
	default:
		return nil, fmt.Errorf("rows scope must be %q or %q", HFRowsAll, HFRowsCurrentView)
	}
	if rowsScope == HFRowsCurrentView && len(p.Filters) == 0 {
		return nil, errors.New("rows scope current_view needs the Data Editor filters that define the view")
	}
	if p.Public && !p.ApprovalConfirmed {
		return nil, errors.New("a public dataset needs ApprovalConfirmed (you have approval to publish this data)")
	}
	excluded, categories := p.ExcludedColumns, p.TaskCategories
	if excluded == nil {
		excluded = []string{}
	}
	if categories == nil {
		categories = []string{}
	}
	payload := map[string]any{
		"client_id":          clientID,
		"llm_usecase_id":     p.TaskID,
		"namespace":          p.Namespace,
		"name":               p.Name,
		"private":            !p.Public,
		"content":            content,
		"rows_scope":         rowsScope,
		"excluded_columns":   excluded,
		"license":            license,
		"task_categories":    categories,
		"approval_confirmed": p.ApprovalConfirmed,
	}
	if len(p.Filters) > 0 {
		payload["filters"] = p.Filters
	}
	if len(p.ExtraColumns) > 0 {
		payload["extra_columns"] = p.ExtraColumns
	}
	if p.Description != "" {
		payload["description"] = p.Description
	}
	return payload, nil
}

// PreviewExport returns the dataset card and statistics an export would publish, without uploading
// anything (POST /hugging-face/export/preview).
func (m *HuggingFaceManager) PreviewExport(ctx context.Context, params HuggingFaceExportParams) (*HuggingFaceExportPreview, error) {
	payload, err := params.payload(m.clientID)
	if err != nil {
		return nil, err
	}
	var resp HuggingFaceExportPreview
	err = m.client.DoJSON(ctx, httpclient.RequestParams{
		Method: "POST", Path: "/hugging-face/export/preview", JSONBody: payload,
	}, &resp)
	return &resp, err
}

// Export publishes a task's data as a Hub dataset repository (POST /hugging-face/export). The export
// runs in the background: Parquet files per split ("train", and "test" for the benchmark), a README
// dataset card with the schema and statistics, and the tags the Hub indexes. Follow it with
// GetExport or WaitForExport.
//
// API errors: 412 no token connected, 400 token rejected or name invalid, 403 the token cannot write
// to the namespace, 409 an export of the task is already running, 503 Hub unreachable.
func (m *HuggingFaceManager) Export(ctx context.Context, params HuggingFaceExportParams) (*HuggingFaceExport, error) {
	payload, err := params.payload(m.clientID)
	if err != nil {
		return nil, err
	}
	var resp HuggingFaceExport
	err = m.client.DoJSON(ctx, httpclient.RequestParams{
		Method: "POST", Path: "/hugging-face/export", JSONBody: payload,
	}, &resp)
	return &resp, err
}

// GetExport returns the status and progress of one export (GET /hugging-face/export/{export_id}).
func (m *HuggingFaceManager) GetExport(ctx context.Context, exportID string) (*HuggingFaceExport, error) {
	var resp HuggingFaceExport
	err := m.client.DoJSON(ctx, httpclient.RequestParams{
		Method: "GET", Path: "/hugging-face/export/" + url.PathEscape(exportID),
		Query: url.Values{"client_id": {m.clientID}},
	}, &resp)
	return &resp, err
}

// ListExports returns the recent exports of a task, newest first (GET /hugging-face/export).
// limit 0 means the platform default (10; at most 50).
func (m *HuggingFaceManager) ListExports(ctx context.Context, taskID string, limit int) ([]HuggingFaceExport, error) {
	query := url.Values{"client_id": {m.clientID}, "llm_usecase_id": {taskID}}
	if limit > 0 {
		query.Set("limit", strconv.Itoa(limit))
	}
	var resp []HuggingFaceExport
	err := m.client.DoJSON(ctx, httpclient.RequestParams{
		Method: "GET", Path: "/hugging-face/export", Query: query,
	}, &resp)
	return resp, err
}

// CancelExport asks a running export to stop (POST /hugging-face/export/{export_id}/cancel); it
// ends as "cancelled" at its next checkpoint.
func (m *HuggingFaceManager) CancelExport(ctx context.Context, exportID string) (*HuggingFaceExport, error) {
	var resp HuggingFaceExport
	err := m.client.DoJSON(ctx, httpclient.RequestParams{
		Method: "POST", Path: "/hugging-face/export/" + url.PathEscape(exportID) + "/cancel",
		Query: url.Values{"client_id": {m.clientID}},
	}, &resp)
	return &resp, err
}

// WaitForExport polls GetExport every pollInterval (3s when zero) until the export is completed,
// failed or cancelled, or ctx is done. It returns the terminal export: inspect Status and
// ErrorCode / ErrorMessage rather than expecting an error for a failed export. When ctx ends
// first, it returns ctx.Err() with the last export polled (nil if none was).
func (m *HuggingFaceManager) WaitForExport(ctx context.Context, exportID string, pollInterval time.Duration) (*HuggingFaceExport, error) {
	if pollInterval <= 0 {
		pollInterval = 3 * time.Second
	}
	var last *HuggingFaceExport
	for {
		export, err := m.GetExport(ctx, exportID)
		if err != nil {
			if ctx.Err() != nil {
				return last, ctx.Err()
			}
			return nil, err
		}
		if export.IsTerminal() {
			return export, nil
		}
		last = export
		select {
		case <-ctx.Done():
			return last, ctx.Err()
		case <-time.After(pollInterval):
		}
	}
}
