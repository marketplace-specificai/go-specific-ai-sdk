package platform

import (
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"strings"
	"sync/atomic"
	"testing"
	"time"
)

const (
	hfTaskID   = "6ae661d99a1efb27333463b0"
	hfExportID = "6ae700000000000000000001"
)

type hfCall struct {
	method string
	path   string
	query  string
	body   map[string]any
}

// hfServer records every request and answers each path from responses.
func hfServer(t *testing.T, responses map[string]any) (*HuggingFaceManager, *[]hfCall) {
	t.Helper()
	calls := &[]hfCall{}
	handler := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		call := hfCall{method: r.Method, path: r.URL.Path, query: r.URL.RawQuery}
		if r.Body != nil {
			_ = json.NewDecoder(r.Body).Decode(&call.body)
		}
		*calls = append(*calls, call)
		resp, ok := responses[r.URL.Path]
		if !ok {
			t.Errorf("unexpected path %s", r.URL.Path)
			w.WriteHeader(http.StatusNotFound)
			return
		}
		if fn, isFn := resp.(func() any); isFn {
			resp = fn()
		}
		_ = json.NewEncoder(w).Encode(resp)
	})
	return &HuggingFaceManager{client: newTestClient(handler), clientID: defaultClientID}, calls
}

func exportDoc(status string, overrides map[string]any) map[string]any {
	doc := map[string]any{
		"export_id":      hfExportID,
		"llm_usecase_id": hfTaskID,
		"repo_id":        "shani-alon/live-walk",
		"url":            "https://huggingface.co/datasets/shani-alon/live-walk",
		"private":        true,
		"content":        "train",
		"rows_scope":     "all",
		"is_update":      false,
		"status":         status,
		"percent":        0,
		"step":           0,
		"steps":          []string{"Preparing", "Converting", "Dataset card", "Uploading"},
		"rows_total":     57000,
		"rows_by_split":  map[string]int{},
		"columns":        []string{"example", "labels"},
	}
	for k, v := range overrides {
		doc[k] = v
	}
	return doc
}

func TestHuggingFaceManager_Connection_NeverCarriesTheToken(t *testing.T) {
	m, calls := hfServer(t, map[string]any{
		"/hugging-face/connection": map[string]any{
			"status": "connected", "username": "shani-alon", "orgs": []string{"specific-ai"},
			"permission": "write", "write_namespaces": []string{"shani-alon", "specific-ai"}, "token_last4": "3f9a",
		},
	})

	conn, err := m.Connection(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	if conn.Status != "connected" || conn.Username != "shani-alon" || conn.TokenLast4 != "3f9a" {
		t.Fatalf("connection = %+v", conn)
	}
	if len(conn.WriteNamespaces) != 2 || conn.WriteNamespaces[1] != "specific-ai" {
		t.Fatalf("write namespaces = %v", conn.WriteNamespaces)
	}
	if (*calls)[0].method != http.MethodGet || (*calls)[0].body != nil {
		t.Fatalf("call = %+v, want a bodiless GET", (*calls)[0])
	}
}

func TestHuggingFaceManager_SearchDatasets_SendsScopeAndFlattensGroups(t *testing.T) {
	m, calls := hfServer(t, map[string]any{
		"/hugging-face/datasets/search": map[string]any{
			"scope": "all", "query": "reviews", "total": 2, "organizations_searched": 1,
			"groups": []map[string]any{
				{"namespace": "shani-alon", "kind": "user", "datasets": []map[string]any{
					{"id": "shani-alon/customer-reviews", "namespace": "shani-alon", "name": "customer-reviews", "rows": 4200, "exported_from_specific": true},
				}},
				{"namespace": "public", "kind": "public", "datasets": []map[string]any{
					{"id": "imdb", "namespace": "", "name": "imdb", "gated": "auto", "too_large": true},
				}},
			},
		},
	})

	result, err := m.SearchDatasets(context.Background(), "reviews", HFScopeAll, 5)
	if err != nil {
		t.Fatal(err)
	}
	body := (*calls)[0].body
	if body["client_id"] != defaultClientID || body["query"] != "reviews" || body["scope"] != "all" || body["limit"] != float64(5) {
		t.Fatalf("body = %v", body)
	}
	items := result.Datasets()
	if len(items) != 2 || items[0].ID != "shani-alon/customer-reviews" || items[1].ID != "imdb" {
		t.Fatalf("datasets = %+v", items)
	}
	if !items[0].ExportedFromSpecific || *items[0].Rows != 4200 || items[1].Rows != nil {
		t.Fatalf("item flags = %+v / %+v", items[0], items[1])
	}
	if items[1].Gated != "auto" || !items[1].TooLarge {
		t.Fatalf("gated/too_large = %v / %v", items[1].Gated, items[1].TooLarge)
	}
}

func TestHuggingFaceManager_SearchDatasets_DefaultsAndRefusesAnUnknownScope(t *testing.T) {
	m, calls := hfServer(t, map[string]any{
		"/hugging-face/datasets/search": map[string]any{"scope": "mine", "query": ""},
	})

	if _, err := m.SearchDatasets(context.Background(), "", "", 0); err != nil {
		t.Fatal(err)
	}
	body := (*calls)[0].body
	if body["scope"] != "mine" {
		t.Fatalf("scope = %v, want mine", body["scope"])
	}
	if _, has := body["limit"]; has {
		t.Fatalf("limit sent for 0: %v", body)
	}

	if _, err := m.SearchDatasets(context.Background(), "x", "everything", 0); err == nil || !strings.Contains(err.Error(), "scope") {
		t.Fatalf("err = %v, want a scope error", err)
	}
	if len(*calls) != 1 {
		t.Fatalf("an invalid scope reached the server: %d calls", len(*calls))
	}
}

func TestHuggingFaceManager_GetDataset(t *testing.T) {
	m, calls := hfServer(t, map[string]any{
		"/hugging-face/datasets/details": map[string]any{
			"id": "shani-alon/customer-reviews", "namespace": "shani-alon", "name": "customer-reviews",
			"url":   "https://huggingface.co/datasets/shani-alon/customer-reviews",
			"gated": "manual", "gated_access_granted": false, "rows": 4200,
			"splits":  []map[string]any{{"name": "train", "rows": 4000}, {"name": "test", "rows": 200}},
			"columns": []string{"text", "label"}, "column_types": []map[string]any{{"name": "text", "type": "string"}},
			"suggested_train_split": "train", "suggested_test_split": "test", "row_limit": 5000000,
			"exported_mapping": map[string]any{"text_column": "text", "label_column": "label"},
			"already_imported": []map[string]any{{"dataset_name": "customer-reviews", "split": "train", "is_benchmark": false}},
			"task_supported":   true,
		},
	})

	details, err := m.GetDataset(context.Background(), "shani-alon/customer-reviews", "ClassificationResponse")
	if err != nil {
		t.Fatal(err)
	}
	body := (*calls)[0].body
	if body["dataset_id"] != "shani-alon/customer-reviews" || body["task_type"] != "ClassificationResponse" {
		t.Fatalf("body = %v", body)
	}
	if details.ID != "shani-alon/customer-reviews" || len(details.Splits) != 2 || *details.Splits[1].Rows != 200 {
		t.Fatalf("details = %+v", details)
	}
	if details.Gated != "manual" || details.GatedAccessGranted == nil || *details.GatedAccessGranted {
		t.Fatalf("gated = %v / %v", details.Gated, details.GatedAccessGranted)
	}
	if details.ExportedMapping["text_column"] != "text" || details.AlreadyImported[0].DatasetName != "customer-reviews" {
		t.Fatalf("mapping / imported = %v / %+v", details.ExportedMapping, details.AlreadyImported)
	}

	if _, err := m.GetDataset(context.Background(), "imdb/imdb", ""); err != nil {
		t.Fatal(err)
	}
	if _, has := (*calls)[1].body["task_type"]; has {
		t.Fatalf("task_type sent when empty: %v", (*calls)[1].body)
	}
}

func TestHuggingFaceManager_GetExportOptionsAndCheckRepo(t *testing.T) {
	m, calls := hfServer(t, map[string]any{
		"/hugging-face/export/options": map[string]any{
			"connection":      map[string]any{"status": "connected", "permission": "write"},
			"namespaces":      []map[string]any{{"name": "shani-alon", "kind": "user", "can_write": true}},
			"task":            map[string]any{"name": "Live walk", "task_type": "ClassificationResponse"},
			"rows":            map[string]int{"train_all": 57000, "train_view": 7921, "benchmark_all": 29000, "benchmark_view": 0},
			"columns":         []map[string]any{{"name": "example", "pii_suspect": false}},
			"licenses":        []map[string]any{{"id": "mit", "label": "MIT"}},
			"task_categories": []map[string]any{{"id": "text-classification", "label": "Text Classification"}},
			"supported":       true,
			"last_export":     exportDoc("completed", map[string]any{"percent": 100}),
		},
		"/hugging-face/export/check-repo": map[string]any{
			"repo_id": "shani-alon/live-walk", "state": "exists_same_task", "message": "Your last export from this task",
			"private": true, "existing_rows": 1693, "last_export_rows": 1693,
		},
	})

	options, err := m.GetExportOptions(context.Background(), hfTaskID, map[string]any{"search": "love"}, nil)
	if err != nil {
		t.Fatal(err)
	}
	body := (*calls)[0].body
	if body["llm_usecase_id"] != hfTaskID || body["filters"].(map[string]any)["search"] != "love" {
		t.Fatalf("options body = %v", body)
	}
	if _, has := body["extra_columns"]; has {
		t.Fatalf("extra_columns sent when nil: %v", body)
	}
	if !options.Namespaces[0].CanWrite || options.Rows["train_view"] != 7921 || options.Licenses[0].ID != "mit" {
		t.Fatalf("options = %+v", options)
	}
	if options.ActiveExport != nil || options.LastExport == nil || !options.LastExport.IsTerminal() {
		t.Fatalf("active/last = %+v / %+v", options.ActiveExport, options.LastExport)
	}

	check, err := m.CheckExportRepo(context.Background(), hfTaskID, "shani-alon", "live-walk")
	if err != nil {
		t.Fatal(err)
	}
	body = (*calls)[1].body
	if body["namespace"] != "shani-alon" || body["name"] != "live-walk" || body["llm_usecase_id"] != hfTaskID {
		t.Fatalf("check body = %v", body)
	}
	if check.State != "exists_same_task" || *check.ExistingRows != 1693 || !*check.Private {
		t.Fatalf("check = %+v", check)
	}
}

func TestHuggingFaceManager_Export_SendsTheFormWithDefaults(t *testing.T) {
	m, calls := hfServer(t, map[string]any{
		"/hugging-face/export": exportDoc("queued", nil),
	})

	export, err := m.Export(context.Background(), HuggingFaceExportParams{TaskID: hfTaskID, Namespace: "shani-alon", Name: "live-walk"})
	if err != nil {
		t.Fatal(err)
	}
	body := (*calls)[0].body
	want := map[string]any{
		"client_id": defaultClientID, "llm_usecase_id": hfTaskID, "namespace": "shani-alon", "name": "live-walk",
		"private": true, "content": "train", "rows_scope": "all", "license": "other", "approval_confirmed": false,
	}
	for key, value := range want {
		if body[key] != value {
			t.Errorf("%s = %v, want %v", key, body[key], value)
		}
	}
	for _, key := range []string{"excluded_columns", "task_categories"} {
		if list, ok := body[key].([]any); !ok || len(list) != 0 {
			t.Errorf("%s = %v, want an empty list", key, body[key])
		}
	}
	for _, key := range []string{"filters", "extra_columns", "description"} {
		if _, has := body[key]; has {
			t.Errorf("%s sent when unset", key)
		}
	}
	if export.ExportID != hfExportID || export.Status != "queued" || export.IsTerminal() {
		t.Fatalf("export = %+v", export)
	}
}

func TestHuggingFaceManager_Export_SendsEveryOptionalField(t *testing.T) {
	m, calls := hfServer(t, map[string]any{
		"/hugging-face/export": exportDoc("queued", map[string]any{"private": false, "content": "train_and_benchmark"}),
	})

	_, err := m.Export(context.Background(), HuggingFaceExportParams{
		TaskID: hfTaskID, Namespace: "specific-ai", Name: "tickets", Public: true,
		Content: HFExportTrainAndBenchmark, RowsScope: HFRowsCurrentView, Filters: map[string]any{"search": "love"},
		ExtraColumns: []string{"is_validated"}, ExcludedColumns: []string{"email"},
		License: "mit", TaskCategories: []string{"text-classification"}, Description: "Support tickets", ApprovalConfirmed: true,
	})
	if err != nil {
		t.Fatal(err)
	}
	body := (*calls)[0].body
	if body["private"] != false || body["approval_confirmed"] != true || body["content"] != "train_and_benchmark" || body["rows_scope"] != "current_view" {
		t.Fatalf("body = %v", body)
	}
	if body["filters"].(map[string]any)["search"] != "love" || body["description"] != "Support tickets" || body["license"] != "mit" {
		t.Fatalf("body = %v", body)
	}
	if body["extra_columns"].([]any)[0] != "is_validated" || body["excluded_columns"].([]any)[0] != "email" || body["task_categories"].([]any)[0] != "text-classification" {
		t.Fatalf("body = %v", body)
	}
}

func TestHuggingFaceManager_Export_RefusesInconsistentParamsBeforeCalling(t *testing.T) {
	cases := map[string]struct {
		params HuggingFaceExportParams
		want   string
	}{
		"unknown content":              {HuggingFaceExportParams{Content: "evaluation"}, "content"},
		"unknown rows scope":           {HuggingFaceExportParams{RowsScope: "view"}, "rows scope"},
		"current view without filters": {HuggingFaceExportParams{RowsScope: HFRowsCurrentView}, "filters"},
		"public without approval":      {HuggingFaceExportParams{Public: true}, "ApprovalConfirmed"},
	}
	for name, tc := range cases {
		t.Run(name, func(t *testing.T) {
			m, calls := hfServer(t, map[string]any{})
			tc.params.TaskID, tc.params.Namespace, tc.params.Name = hfTaskID, "shani-alon", "live-walk"
			if _, err := m.Export(context.Background(), tc.params); err == nil || !strings.Contains(err.Error(), tc.want) {
				t.Fatalf("Export err = %v, want %q", err, tc.want)
			}
			if _, err := m.PreviewExport(context.Background(), tc.params); err == nil || !strings.Contains(err.Error(), tc.want) {
				t.Fatalf("PreviewExport err = %v, want %q", err, tc.want)
			}
			if len(*calls) != 0 {
				t.Fatalf("%d calls reached the server", len(*calls))
			}
		})
	}
}

func TestHuggingFaceManager_PreviewExport(t *testing.T) {
	m, calls := hfServer(t, map[string]any{
		"/hugging-face/export/preview": map[string]any{
			"repo_id": "shani-alon/live-walk", "readme": "---\nlicense: other\n---\n# Live walk", "pretty_name": "Live walk",
			"private": true, "rows": 57000, "splits": []map[string]any{{"name": "train", "rows": 57000}},
			"columns": []string{"example", "labels"}, "stats": map[string]any{"languages": []map[string]any{{"code": "en", "percent": 99.2}}},
			"size_bytes": 12345678, "file_format": "parquet", "scope_note": "Distribution of the whole dataset.",
			"hub_tags": map[string]any{"size_categories": []string{"10K<n<100K"}},
		},
	})

	preview, err := m.PreviewExport(context.Background(), HuggingFaceExportParams{TaskID: hfTaskID, Namespace: "shani-alon", Name: "live-walk"})
	if err != nil {
		t.Fatal(err)
	}
	if (*calls)[0].path != "/hugging-face/export/preview" || (*calls)[0].body["llm_usecase_id"] != hfTaskID {
		t.Fatalf("call = %+v", (*calls)[0])
	}
	if !strings.HasPrefix(preview.Readme, "---") || preview.FileFormat != "parquet" || preview.ScopeNote == "" || preview.SizeBytes != 12345678 || preview.Rows != 57000 {
		t.Fatalf("preview = %+v", preview)
	}
}

func TestHuggingFaceManager_GetListCancel_PassClientIDAsQuery(t *testing.T) {
	m, calls := hfServer(t, map[string]any{
		"/hugging-face/export/" + hfExportID:             exportDoc("uploading", map[string]any{"percent": 80}),
		"/hugging-face/export":                           []map[string]any{exportDoc("completed", nil), exportDoc("failed", nil)},
		"/hugging-face/export/" + hfExportID + "/cancel": exportDoc("uploading", map[string]any{"cancel_requested": true}),
	})
	ctx := context.Background()

	one, err := m.GetExport(ctx, hfExportID)
	if err != nil || one.Status != "uploading" || one.Percent != 80 {
		t.Fatalf("GetExport = %+v, %v", one, err)
	}
	many, err := m.ListExports(ctx, hfTaskID, 2)
	if err != nil || len(many) != 2 || many[0].Status != "completed" || many[1].Status != "failed" {
		t.Fatalf("ListExports = %+v, %v", many, err)
	}
	cancelled, err := m.CancelExport(ctx, hfExportID)
	if err != nil || !cancelled.CancelRequested {
		t.Fatalf("CancelExport = %+v, %v", cancelled, err)
	}

	if (*calls)[0].method != http.MethodGet || (*calls)[0].query != "client_id="+defaultClientID {
		t.Fatalf("get call = %+v", (*calls)[0])
	}
	if (*calls)[1].query != "client_id="+defaultClientID+"&limit=2&llm_usecase_id="+hfTaskID {
		t.Fatalf("list query = %s", (*calls)[1].query)
	}
	if (*calls)[2].method != http.MethodPost || (*calls)[2].query != "client_id="+defaultClientID {
		t.Fatalf("cancel call = %+v", (*calls)[2])
	}
}

func TestHuggingFaceManager_ListExports_WithoutLimitLeavesItToThePlatform(t *testing.T) {
	m, calls := hfServer(t, map[string]any{"/hugging-face/export": []map[string]any{}})

	many, err := m.ListExports(context.Background(), hfTaskID, 0)
	if err != nil || len(many) != 0 {
		t.Fatalf("ListExports = %+v, %v", many, err)
	}
	if strings.Contains((*calls)[0].query, "limit") {
		t.Fatalf("limit sent for 0: %s", (*calls)[0].query)
	}
}

func TestHuggingFaceManager_WaitForExport_PollsUntilTerminal(t *testing.T) {
	var polls int32
	statuses := []string{"converting", "uploading", "completed"}
	m, _ := hfServer(t, map[string]any{
		"/hugging-face/export/" + hfExportID: func() any {
			n := atomic.AddInt32(&polls, 1)
			return exportDoc(statuses[n-1], nil)
		},
	})

	final, err := m.WaitForExport(context.Background(), hfExportID, time.Millisecond)
	if err != nil {
		t.Fatal(err)
	}
	if final.Status != "completed" || atomic.LoadInt32(&polls) != 3 {
		t.Fatalf("final = %s after %d polls", final.Status, polls)
	}
}

func TestHuggingFaceManager_WaitForExport_ReturnsAFailedExportWithoutAnError(t *testing.T) {
	m, _ := hfServer(t, map[string]any{
		"/hugging-face/export/" + hfExportID: exportDoc("failed", map[string]any{
			"error_code": "token_rejected", "error_message": "Reconnect it in Settings.",
		}),
	})

	final, err := m.WaitForExport(context.Background(), hfExportID, time.Millisecond)
	if err != nil {
		t.Fatal(err)
	}
	if final.Status != "failed" || final.ErrorCode != "token_rejected" {
		t.Fatalf("final = %+v", final)
	}
}

func TestHuggingFaceManager_WaitForExport_StopsWhenTheContextEnds(t *testing.T) {
	m, _ := hfServer(t, map[string]any{
		"/hugging-face/export/" + hfExportID: exportDoc("uploading", map[string]any{"percent": 50}),
	})
	ctx, cancel := context.WithTimeout(context.Background(), 300*time.Millisecond)
	defer cancel()

	last, err := m.WaitForExport(ctx, hfExportID, 20*time.Millisecond)
	if !errors.Is(err, context.DeadlineExceeded) {
		t.Fatalf("err = %v, want the context deadline", err)
	}
	if last == nil || last.Status != "uploading" {
		t.Fatalf("last = %+v, want the last polled export", last)
	}
}

func TestAssetsManager_UploadHuggingFaceDataset_UnlabeledHandlingAndRevisionOnlyWhenSet(t *testing.T) {
	var bodies []map[string]any
	hc := newTestClient(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var body map[string]any
		_ = json.NewDecoder(r.Body).Decode(&body)
		bodies = append(bodies, body)
		_ = json.NewEncoder(w).Encode(map[string]any{"success": true, "status_id": "s-1"})
	}))
	am := &AssetsManager{client: hc, clientID: defaultClientID}
	base := UploadHuggingFaceDatasetParams{DatasetID: "imdb", LabelColumn: "label", TextColumn: "text", TaskType: "ClassificationResponse", TrainSplit: "train"}

	if _, err := am.UploadHuggingFaceDataset(context.Background(), base); err != nil {
		t.Fatal(err)
	}
	withExtras := base
	withExtras.EmptyMultilabelHandling, withExtras.Revision = "unlabeled", "abc123"
	if _, err := am.UploadHuggingFaceDataset(context.Background(), withExtras); err != nil {
		t.Fatal(err)
	}

	for _, key := range []string{"empty_multilabel_handling", "revision"} {
		if _, has := bodies[0][key]; has {
			t.Errorf("%s sent when unset", key)
		}
	}
	if bodies[1]["empty_multilabel_handling"] != "unlabeled" || bodies[1]["revision"] != "abc123" {
		t.Fatalf("body = %v", bodies[1])
	}
}
