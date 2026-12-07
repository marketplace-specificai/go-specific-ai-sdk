# SpecificAI Go SDK

Go client library for the [SpecificAI](https://specific.ai) platform. Manage tasks, datasets, trainings, and models programmatically, run inference against deployed models, and collect traces for continuous improvement.

## Installation

```bash
go get github.com/marketplace-specificai/go-specific-ai-sdk@latest
```

## Quick Start

### Environment Variables

The SDK reads these environment variables as defaults:

| Variable | Purpose |
|---|---|
| `SPECIFIC_AI_BASE_URL` | Platform backend URL (e.g. `https://platform.specific.ai`) |
| `SPECIFIC_AI_API_KEY` | API key (`sk_...`) |

### Platform API

```go
package main

import (
    "context"
    "fmt"
    "log"

    specificai "github.com/marketplace-specificai/go-specific-ai-sdk"
    "github.com/marketplace-specificai/go-specific-ai-sdk/platform"
)

func main() {
    client, err := specificai.NewClient(
        specificai.WithBaseURL("https://platform.specific.ai"),
        specificai.WithAPIKey("sk_your_key_here"),
    )
    if err != nil { log.Fatal(err) }
    defer client.Close()

    ctx := context.Background()

    // List tasks
    groups, _ := client.Tasks.List(ctx)
    for _, g := range groups {
        for _, t := range g.IterTasks() {
            fmt.Printf("%s: %s\n", t.TaskName, t.TaskType)
        }
    }

    // Create a task
    resp, _ := client.Tasks.Create(ctx, "my_project", []platform.TaskCreate{
        {TaskName: "sentiment", TaskType: "ClassificationResponse"},
    }, "Classify sentiment")
    fmt.Println("Created:", resp.CreatedTaskIDs)
}
```

### Inference with Tracing

```go
client, err := specificai.NewClient(
    specificai.WithBaseURL("https://platform.specific.ai"),
    specificai.WithTrace(true),
    specificai.WithInferenceURL("http://triton:8000"),
)
if err != nil { log.Fatal(err) }
defer client.Close()

resp, err := client.Create(ctx, "Great product!", "sentiment", "my_project", "")
// resp is an inference.LMResponse (ClassificationResponse, GenerationResponse, or EntityRecognitionResponse)
```

### Logging external model interactions

Use the task-specific `Log*` methods to record a prompt/response pair from an
external (non-SpecificAI) model into the platform, so the usecase is created with
the correct task type. The record is added to an existing Task or used to
bootstrap a new one with the same `taskName` and `projectName`. Logging requires
`WithBaseURL` and is fire-and-forget, so call `Close` to flush pending records
before exit. Pass nil labels / nil entities / an empty summary to log only the
example (no response).

Optional settings are passed as functional options: `WithMultilabel()` marks a
classification task as multi-label (defaults to single-label) and
`WithModelName("...")` sets the external model name (left null when omitted).

```go
client, err := specificai.NewClient(specificai.WithBaseURL("https://platform.specific.ai"))
if err != nil { log.Fatal(err) }
defer client.Close()

// Classification (multi-label and model name are optional):
err = client.LogClassification(ctx, "prompt sent to your model", []string{"Negative"},
    "sentiment", "my_project", specificai.WithMultilabel(), specificai.WithModelName("my-external-model"))

// Summarization (model name omitted => left null):
err = client.LogSummarization(ctx, "prompt", "a short summary", "doc_summary", "my_project")

// Entity recognition:
err = client.LogEntityRecognition(ctx, "prompt", []inference.Entity{ /* ... */ },
    "entity_extraction", "my_project", specificai.WithModelName("my-external-model"))
```

### OpenAI Wrapper

Wraps OpenAI Chat Completions with automatic tracing. Optionally routes through SpecificAI's optimized models with fallback to OpenAI.

```go
import "github.com/marketplace-specificai/go-specific-ai-sdk/inference"

client, _ := inference.NewOpenAIClient(inference.OpenAIClientConfig{
    APIKey:                "sk-your-openai-key",
    SpecificAIURL:         "https://platform.specific.ai",
    SpecificAIAPIKey:      "sk_...", // authenticates SpecificAI inference and traces; defaults to $SPECIFIC_AI_API_KEY
    SpecificAIWorkspaceID: "your-workspace-id",
    SpecificAIModelID:     "6890bd049414abe1d38d3bf7.v1", // {usecase_id}.v{version}
    UseSpecificAIInference: true,
})
defer client.Close()

resp, _ := client.CreateCompletion(ctx, "gpt-4o-mini",
    []inference.OpenAIMessage{{Role: "user", Content: "Classify: Great product!"}},
    "sentiment", "my_project", nil,
)
fmt.Println(resp.Choices[0].Message.Content)
```

### Anthropic Wrapper

```go
client, _ := inference.NewAnthropicClient(inference.AnthropicClientConfig{
    APIKey:                "sk-ant-your-key",
    SpecificAIURL:         "https://platform.specific.ai",
    SpecificAIAPIKey:      "sk_...", // authenticates SpecificAI inference and traces; defaults to $SPECIFIC_AI_API_KEY
    SpecificAIWorkspaceID: "your-workspace-id",
    SpecificAIModelID:     "6890bd049414abe1d38d3bf7.v1", // {usecase_id}.v{version}
    UseSpecificAIInference: true,
})
defer client.Close()

resp, _ := client.CreateMessage(ctx, "claude-sonnet-4-20250514",
    []inference.AnthropicMessage{{Role: "user", Content: "Classify: Terrible service"}},
    "sentiment", "my_project", nil,
)
fmt.Println(resp.Content[0].Text)
```

## Configuration Options

All options use the functional options pattern (`WithXxx`):

| Option | Default | Description |
|---|---|---|
| `WithBaseURL(url)` | `$SPECIFIC_AI_BASE_URL` | Backend URL |
| `WithAPIKey(key)` | `$SPECIFIC_AI_API_KEY` | Bearer API key |
| `WithTrace(bool)` | `false` | Enable trace collection (requires base URL) |
| `WithInferenceURL(url)` | — | Direct inference (Triton) URL |
| `WithTimeout(duration)` | `30s` | HTTP request timeout |
| `WithAPIKeyHeader(name)` | `"Authorization"` | Auth header name |
| `WithAPIKeyPrefix(prefix)` | `"Bearer"` | Auth header prefix |
| `WithSessionCookie(name, value)` | — | Cookie-based auth |

## Platform Managers

### Tasks (`client.Tasks`)

| Method | Description |
|---|---|
| `List(ctx)` | List all tasks grouped by project |
| `Get(ctx, taskID)` | Fetch a single task |
| `Create(ctx, projectName, tasks, projectGoal)` | Create tasks |
| `Edit(ctx, taskID, params)` | Update task fields (incl. `AutonomyLevel` / `AgentConfig`) |
| `DiscoverAgentTools(ctx, params)` | List the tools an MCP server or OpenAPI spec exposes |
| `BuildToolSource(ctx, params)` | Build one `AgentConfig.ToolSources` entry (discovers tools live) |
| `SaveTeacherAndPrompt(ctx, ...)` | Set teacher model and prompt |
| `SaveTeacher(ctx, params)` | Same, plus the teacher's system prompt (`TeacherSystemPrompt`, what an agentic teacher does with its tools) |
| `SetComparisonConfig(ctx, ...)` | Configure comparison mode |
| `Delete(ctx, taskID)` | Delete a task |

#### Agentic tasks

A generative task with `AutonomyLevel` 2 to 4 is trained and evaluated as a tool-calling
agent. Its tools come from `AgentConfig.ToolSources`; build each source with
`BuildToolSource`, which runs the same live discovery the Agent Config wizard step does:

```go
source, err := client.Tasks.BuildToolSource(ctx, platform.ToolSourceParams{
    Type:  platform.ToolSourceMCP,
    URL:   "https://mcp.example.com/mcp",
    Tools: []string{"find_hotel", "book_hotel"}, // empty: every discovered tool
})
if err != nil {
    log.Fatal(err)
}
_, err = client.Tasks.Create(ctx, "agents", []platform.TaskCreate{{
    TaskName:      "hotel-agent",
    TaskType:      "SummarizationResponse",
    TaskGoal:      "Book hotels for travellers",
    AutonomyLevel: platform.AutonomyAgentDecidesTools,
    AgentConfig:   &platform.AgentConfig{ToolSources: []platform.ToolSource{*source}},
}}, "")
```

Upload the agent's conversations with `DatasetConfig.TrajectoryMapping` (the column
holding each row's messages), and read the evaluation's Agentic Metrics with
`metrics.AgenticMetrics()` (success rate, turn count, tools used; `nil` for other tasks).
`DownloadDataset` / `DownloadDatasetRecords` return every record with its `trajectory`.

### Assets (`client.Assets`)

| Method | Description |
|---|---|
| `UploadDataset(ctx, params)` | Upload a local file as dataset/benchmark (`Config.TrajectoryMapping` for agentic data) |
| `UploadHuggingFaceDataset(ctx, params)` | Import a Hugging Face dataset (`EmptyMultilabelHandling` for rows without a label, `Revision` to pin the Hub commit) |
| `GetUploadStatus(ctx, statusID)` | Check upload processing status |
| `GetFileColumns(ctx, filePath)` | Infer columns from a local file |
| `GetFileLabels(ctx, ...)` | Infer labels from a file column |
| `DeleteDataset(ctx, ...)` | Delete a dataset/benchmark |
| `DownloadDataset(ctx, params)` | Download a dataset/benchmark as raw JSON or CSV bytes |
| `DownloadDatasetRecords(ctx, params)` | Download a dataset/benchmark as parsed records (agentic rows carry `trajectory`) |
| `GetLowConfidenceSamples(ctx, ...)` | Fetch samples for re-annotation |

### Trainings (`client.Trainings`)

| Method | Description |
|---|---|
| `Start(ctx, params)` | Start a training run |
| `Stop(ctx, taskID)` | Stop the current training |
| `List(ctx)` | List all training jobs |
| `Get(ctx, distillationEventID)` | Get training by event ID |
| `GetLatest(ctx, taskID)` | Get the latest training for a task |

### Models (`client.Models`)

| Method | Description |
|---|---|
| `GetMetrics(ctx, params)` | Fetch evaluation metrics (`metrics.AgenticMetrics()` for agentic tasks) |
| `ListVersions(ctx, taskID)` | List model versions with metrics |
| `DeleteVersion(ctx, taskID, version)` | Delete a model version |
| `Deploy(ctx, ...)` | Deploy/undeploy a model |
| `Evaluate(ctx, taskID, version)` | Trigger re-evaluation |
| `GetBenchmarkPredictions(ctx, params)` | Fetch benchmark predictions |
| `DownloadModel(ctx, ...)` | Download a model artifact |

### Hugging Face (`client.HuggingFace`)

The Hub, with the token the API key's user connected under Settings > Hugging Face in the
web app. The token is never returned and cannot be set or removed through the API; `Connection`
reports what is stored (`Permission` must be `write` to export). Importing stays on
`client.Assets.UploadHuggingFaceDataset`.

| Method | Description |
|---|---|
| `Connection(ctx)` | Connected account: `Status`, `Username`, `Orgs`, `Permission`, `WriteNamespaces`, `TokenLast4` |
| `SearchDatasets(ctx, query, scope, limit)` | `HFScopeMine` (own and organization datasets) or `HFScopeAll` (public Hub); a dataset link resolves to that dataset; `.Datasets()` flattens the groups |
| `GetDataset(ctx, datasetID, taskType)` | Splits, columns, revision, suggested splits, gated access, the mapping a SpecificAI export left, earlier imports, `TaskSupported` |
| `GetExportOptions(ctx, taskID, filters, extraColumns)` | Writable namespaces, row counts, columns (each `name` and `pii_suspect`), licenses, task categories, active / last export |
| `CheckExportRepo(ctx, taskID, namespace, name)` | `available`, `exists_same_task`, `exists_workspace`, `exists_other`, `invalid`, `no_write` |
| `PreviewExport(ctx, params)` | Dataset card and statistics without uploading |
| `Export(ctx, params)` | Start a background export (`HuggingFaceExportParams`: `Content`, `RowsScope`, `Public` + `ApprovalConfirmed`, `ExcludedColumns`, `License`, ...) |
| `GetExport` / `ListExports` / `CancelExport` | Follow or stop a run |
| `WaitForExport(ctx, exportID, pollInterval)` | Poll until `completed`, `failed` or `cancelled` (`IsTerminal()`); returns the last status with `ctx.Err()` on timeout |

```go
hub := client.HuggingFace
conn, _ := hub.Connection(ctx)
if conn.Permission != "write" {
    log.Fatal("connect a Hugging Face token with write access under Settings > Hugging Face")
}
options, _ := hub.GetExportOptions(ctx, taskID, nil, nil)
started, err := hub.Export(ctx, platform.HuggingFaceExportParams{
    TaskID:    taskID,
    Namespace: options.Namespaces[0].Name,
    Name:      "tickets",
    Content:   platform.HFExportTrainAndBenchmark,
    License:   "mit",
})
if err != nil {
    log.Fatal(err)
}
ctx, cancel := context.WithTimeout(ctx, time.Hour)
defer cancel()
done, err := hub.WaitForExport(ctx, started.ExportID, 3*time.Second)
fmt.Println(done.Status, done.URL, err)
```

## Agentic harness

An agentic model scores best under the loop it was trained and evaluated with: the same system
prompt, tool schemas, nudges, retries and limits. Package `harness` runs that loop on your side
and calls your tools; the configuration comes from the task's harness contract.

```go
import "github.com/marketplace-specificai/go-specific-ai-sdk/harness"

type SearchArgs struct {
    Area string `json:"area" jsonschema:"Part of town"`
    Food string `json:"food,omitempty" jsonschema:"Cuisine, if any"`
}

search := harness.Func("search_restaurant", "Find restaurants.",
    func(ctx context.Context, args SearchArgs) (any, error) { return db.Search(args.Area, args.Food) })

// A model deployed on the platform. The harness contract is fetched unless WithContract gives one.
h, err := client.Harness(ctx, harness.WithTaskName("restaurant-agent"), harness.WithTools(search))

// Or any OpenAI-compatible server, e.g. the downloaded model on vLLM, with the download's contract.
h, err = harness.NewFromEndpoint(ctx, "http://localhost:8000/v1", "restaurant-agent",
    harness.WithContractFile("harness_contract.json"),
    harness.WithToolProviders(harness.MCPTools("https://mcp.example.com/mcp", harness.MCPToolsOptions{})))

conv := h.Conversation()
for event, err := range conv.Send(ctx, "Find a cheap restaurant in the north") { // events as they happen
    if err != nil { log.Fatal(err) }
    fmt.Println(event.Type(), event)
}
answer, err := conv.Ask(ctx, "Does it serve Thai food?") // history carries over
```

- **Tools:** Go functions (`harness.Func[T]` derives the schema from `T`; `harness.NewTool`
  takes a hand-written one), `harness.MCPTools(url, ...)` (streamable HTTP, then SSE) and
  `harness.HTTPTools(baseURL, ...)` (`POST {baseURL}/{tool_name}`, as the platform calls API tool
  sources). Every tool in the contract needs an implementation with the same name, and the
  contract's schemas are what the model sees. A tool the contract does not list is offered
  with a warning.
- **Events:** `*AssistantTurn`, `*ToolResult`, `*Nudge`, then `*FinalAnswer` (`Answer`,
  `Reasoning`, `Reason`). Breaking out of the loop leaves the conversation unchanged.
- **System prompt:** `conv.ReplaceSystemPrompt("...", true)` runs one conversation with its own
  system prompt instead of the contract's; the bool appends the contract's tool hints.
- **System prompt fields:** `h.Conversation(harness.WithFields(map[string]string{"channel": "email"}))`
  fills the system prompt's `{{channel}}`, as the platform fills dataset fields per row.
  `{{example}}` is the conversation's first message unless the fields have an `example`. A field
  with no value stays as written, with a warning on the `WithLogger` logger.
- **Ending a run:** the model answers in plain text or with the built-in `final_answer` tool,
  after at least one successful tool call. As in the platform's evaluation, the reasoning
  template is not enforced; pass `harness.WithEnforceReasoning(true)` to enforce it.
- **vLLM:** a stock `vllm serve <base> --enable-lora --lora-modules restaurant-agent=<adapter>`
  works. Tool calls the server leaves in the message text are parsed client side, and a server
  that rejects `tool_choice` is retried without it.
- `harness.New(ctx, ...)` works without a `Client` (`WithAPIKey`, `WithBaseURL`, or
  `SPECIFIC_AI_API_KEY` / `SPECIFIC_AI_BASE_URL`); `harness.NewWithModel` takes your own `ChatModel`.

## Error Handling

The SDK returns typed errors for different HTTP status codes:

```go
import "errors"

_, err := client.Tasks.Get(ctx, "nonexistent")

var notFound *specificai.NotFoundError
if errors.As(err, &notFound) {
    fmt.Println("Task not found")
}

var authErr *specificai.AuthenticationError
if errors.As(err, &authErr) {
    fmt.Println("Invalid API key")
}
```

Error types: `AuthenticationError` (401), `PermissionDeniedError` (403), `NotFoundError` (404), `RateLimitError` (429), `ValidationError` (400/422), `ServerError` (5xx), `NetworkError` (transport).

## Running Tests

```bash
cd go-sdk
go test -race ./...
```

## Examples

See the [examples/](examples/) directory for complete working examples:

- [Platform Tasks](examples/platform_tasks/) — Create and list tasks
- [Platform Training](examples/platform_training/) — Configure, train, and evaluate models
- [Direct Inference](examples/direct_inference/) — Run inference against deployed models
- [Log](examples/log/) — Log external (non-SpecificAI) model interactions into the platform
- [OpenAI Wrapper](examples/openai/) — OpenAI Chat Completions with tracing
- [Anthropic Wrapper](examples/anthropic/) — Anthropic Messages API with tracing
- [Harness on the platform](examples/harness_platform/) — Run a deployed agentic model with Go tools
- [Harness on vLLM](examples/harness_vllm/) — Run a downloaded agentic model served on vLLM

## License

See the repository root LICENSE file.
