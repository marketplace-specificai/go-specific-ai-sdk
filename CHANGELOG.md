# Changelog

All notable changes to the SpecificAI Go SDK are documented here. The format
follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the module
adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

Every release carries a **capability table** so a reader can answer "what can a
customer on this version actually do?" without downloading the module. The
Python SDK spent two months with `inference_url` in the repository and absent
from PyPI, and nobody noticed because no such table existed.

The rows below for published versions were verified by downloading the module
zips from `proxy.golang.org` and grepping them, not by reading this repository.
Module path: `github.com/marketplace-specificai/go-specific-ai-sdk`.

## [v0.4.1] - Unreleased

### Fixed

- With `WithTrace(true)`, `Create` with a model ID and no task name (which is what
  `CreateByModelID` does) sent a trace with an empty task and project name. It now sends no trace
  and logs why. Pass the task and project names with the model ID to trace the call, as the
  downloaded query files do.
- The `Create` examples in the package doc and `INSTALL.md` pass the trailing model ID argument.

### Capabilities

Everything in the v0.3.0 table still holds.

| Capability | Supported |
| --- | --- |
| A traced model-ID call without a task name sends no unlabeled trace | **Yes (v0.3.0 sent one)** |
| Published to the Go module proxy | **No — pending (the proxy is on v0.3.0)** |

## [v0.3.0] - 2026-12-07

Published to the Go module proxy on 2026-12-07, dispatched from `staging` ahead of the merge
to `main`.

### Added

- Package `harness`: run an agentic model with the loop, system prompt, tool schemas and limits
  it was trained and evaluated with (a port of the platform's agentic evaluation loop).
  `harness.New` targets a task's deployed model (`WithTaskName` / `WithTaskID`); its harness
  contract is fetched from `GET /public/harness-contract/{task_id}` unless `WithContract` or
  `WithContractFile` gives one. `harness.NewFromEndpoint` targets any OpenAI-compatible server,
  such as a downloaded model on vLLM; tool calls a stock `vllm serve` leaves in the message
  text are parsed client side. `NewWithModel` takes your own `ChatModel`.
  `Conversation.Send` is an `iter.Seq2[Event, error]` of `*AssistantTurn`, `*ToolResult`,
  `*Nudge` and `*FinalAnswer`; `Ask` returns only the answer, and the history carries over
  between sends. Tools: Go functions (`Func[T]` with a schema derived from `T`, `NewTool`),
  `MCPTools` (streamable HTTP, then SSE) and `HTTPTools` (`POST {base}/{tool}`). The contract's
  schemas win: a contract tool without an implementation is an error, and an extra tool is
  offered with a warning. `Client.Harness` uses the client's address and API key.
  As in the platform's evaluation, the reasoning gate and observation simplification are off
  whatever the contract says (`WithEnforceReasoning`, `WithSimplification` turn them on).
  `Conversation.ReplaceSystemPrompt(systemPrompt, injectHints)` gives one conversation its own
  system prompt. `Harness.Conversation(WithFields(...))` fills the system prompt's `{{field}}`
  tokens as the platform does per row; `{{example}}` is the first message.
  A `final_answer` before any successful tool call is rejected with a nudge to call one; the
  count is per conversation, so a follow-up answered from earlier calls is accepted, and after
  three rejections the next `final_answer` is accepted anyway, so a model that insists (as one
  decoding greedily does) does not loop until the turn budget runs out.
- `ModelManager.GetHarnessContract(ctx, taskID, version)`.
- `client.HuggingFace` (`HuggingFaceManager`): `Connection` (the Hugging Face account connected
  for the API key's user; never the token), `SearchDatasets` (`HFScopeMine` / `HFScopeAll`),
  `GetDataset`, and the export flow `GetExportOptions`, `CheckExportRepo`, `PreviewExport`,
  `Export`, `GetExport`, `ListExports`, `CancelExport`, `WaitForExport`, publishing a task's
  training data, benchmarks or both as a Hub dataset (Parquet per split plus a dataset card).
  Connecting, replacing or removing the token stays in the web app (Settings > Hugging Face).
- `UploadHuggingFaceDatasetParams.EmptyMultilabelHandling` (`none_selected` | `unlabeled` |
  `exclude`) and `.Revision`.
- Schemas: `HuggingFaceConnection`, `HuggingFaceDatasetSearch`, `HuggingFaceDatasetDetails`,
  `HuggingFaceExportOptions`, `HuggingFaceExportRepoCheck`, `HuggingFaceExportPreview`,
  `HuggingFaceExport` (`IsTerminal`).

### Capabilities

| Capability | Supported |
| --- | --- |
| Agentic harness — `harness.New`, `harness.NewFromEndpoint` | **Yes (first release with it)** |
| Hugging Face browse and export — `client.HuggingFace` | **Yes (first release with it)** |
| Published to the Go module proxy | **Yes (2026-12-07)** |

## [v0.2.0] - 2026-11-17

The minor bump is for the breaking inference change below: the platform no
longer serves `/public/triton/`, so gateway inference now names the model by ID.

### Changed (breaking)

- Gateway inference goes to `{baseURL}/{workspaceID}/models/{modelID}/infer`,
  where `modelID` is `"{usecase_id}.v{version}"` (`ModelManager.GetEndpoint`
  returns it). The `/public/api/inference_path` lookup and the `/public/triton`
  fallback are gone, so a gateway call without `WithWorkspaceID` and a model ID
  now returns an error instead of addressing the model by project and task name.
  Direct Triton (`WithInferenceURL`) is unchanged and now requires both names.
- `Client.Create` and `inference.Client.Infer` take a trailing `modelID string`;
  pass `""` for direct Triton.
- With `UseSpecificAIInference`, the OpenAI and Anthropic wrappers infer on
  `SpecificAIModelID` in workspace `SpecificAIWorkspaceID` (new config fields)
  and ignore the task and project names they are given.

### Fixed

- `Assets.UploadDataset` failed on every platform with `HTTP 422: Field
  required`: it sent `/create-dataset-upload-url` and `/complete-dataset-upload`
  as JSON, and both routes read form fields. Both now go as a urlencoded form
  (new `httpclient.RequestParams.FormBody`), `DynamicFieldsInPromptTemplate` is
  sent as well, and an unset `LabelMappings` / `RelationsMappings` is sent as
  `{}` rather than `null`. The PUT to the signed storage URL still carries no API
  key or cookie; `assets_test.go` now pins that.
- The platform client (`internal/httpclient`) followed a redirect to any host,
  or from HTTPS down to HTTP, and re-sent the API key, session cookie and body
  there. It now follows only within the same host and never down from HTTPS,
  like the inference client; any other redirect comes back unfollowed as an
  `HTTP 3xx` error and is not retried.

### Added

- `WithWorkspaceID` option, `inference.Client.SetWorkspaceID`, and
  `Client.CreateByModelID(ctx, message, modelID)` for gateway inference.
- `ModelManager.GetEndpoint(ctx, taskID)` (`GET /public/inference-endpoint/{taskID}`)
  returns a deployed task's `model_id` and `model_url`.
- `TaskManager.Create` and `TaskManager.Edit` return an error for a task name
  longer than the platform accepts (32 characters by default; the platform's
  `NAME_MAX_LENGTH`; a new name may also only contain English letters, digits
  and hyphens, which the platform checks), before the request is sent. The limit comes from the
  platform's `GET /name-limits`, asked once per `TaskManager`; a platform that
  does not serve it leaves the check to the platform. `Edit` keeps the task's
  stored name.

### Capabilities

| Capability | Supported |
| --- | --- |
| Platform automation — tasks, assets, trainings, models | Yes |
| Dataset upload — `Assets.UploadDataset` | **Yes — first release where it works** |
| Gateway inference — `WithBaseURL` + `WithWorkspaceID` + model ID | Yes (**breaking**: by model ID only) |
| Direct Triton inference — `WithInferenceURL` | Yes (since v0.0.3) |
| Tracing of SpecificAI model calls — `WithTrace` | Yes |
| OpenAI and Anthropic wrappers | Yes |
| Automatic base-model selection — empty `BaseModelName` | Yes (since v0.1.0) |
| Published to the Go module proxy | Yes |

## [v0.1.0] - 2026-10-25

The Go SDK was **not** affected by the publish drift that motivated this
release cycle: `WithInferenceURL` has been in every published version since
v0.0.3, so Go customers have always had direct-Triton inference. Go is the
reference for what the other two SDKs should look like, not a victim.

The minor bump (planned as v0.0.5) is for the one behaviour change below: an
empty `BaseModelName` no longer means BERT.

### Changed

- `TrainingManager.Start` no longer defaults `StartParams.BaseModelName` to
  `"bert-base-uncased"`. Empty now means **Automatic**: the SDK omits
  `base_distilled_model` and `base_model_name`, and the trainer picks the base
  model (hyperparameter search for encoder tasks, the default decoder for
  summarization and generation). A non-empty value pins that model, and an
  unsupported one fails the training with an explanatory status message.
  Callers that relied on the old default and want BERT must now set
  `BaseModelName: "bert-base-uncased"` explicitly. v0.0.4 and earlier still
  send it, and the platform now treats it as a pinned choice rather than a
  placeholder.
- `Start` sends `task_type` on the training payload too.
- `inference.Client` asks the platform which path to use, instead of assuming
  `{gatewayRoot}/public/triton`. On the SpecificAI-hosted platform that path
  names the workspace a model was deployed from, so that two customers
  deploying the same project and task name get one URL each. The client fetches
  it once on its first `Infer` (`GET {gatewayRoot}/public/api/inference_path`,
  authenticated with the API key it already holds) and keeps the answer, so
  **no caller code changes and nobody handles a workspace id**. Against a
  self-hosted install the answer is the un-scoped prefix and every URL is
  byte-identical to before; a lookup that cannot be made — an older backend, or
  a blip — leaves the client on that prefix and is retried rather than cached.
  `WithInferenceURL` is untouched: a Triton you point at directly is never
  looked up.
- `inference.Client` follows a redirect as a POST. A gateway that terminates TLS
  answers plain HTTP with a 301, and Go's default client retries a redirected
  POST as a bodiless GET with no `Authorization` header, so a `BaseURL` typed
  with `http://` used to fail with something unrelated to the real mistake. The
  platform client has handled this since it was written; the inference client
  did not. Nothing is rewritten, so `WithInferenceURL("http://triton:8000")` —
  a Triton with no HTTPS listener — is unaffected. Only the host that was asked
  is followed, and never back down to HTTP: replaying by hand skips the header
  stripping `net/http` does across hosts, so an unrelated `Location` would
  otherwise receive the API key and the prompt. A refused hop returns an error
  naming both URLs rather than being followed.

### Added

- `TestWithInferenceURL` in `client_test.go`: asserts the option is honoured
  verbatim as the Triton base, that a client built with `WithInferenceURL` alone
  (no `WithBaseURL`) can run inference, and that omitting it derives
  `{gatewayRoot}/public/triton` instead.
- `SpecificAIAPIKey` on `OpenAIClientConfig` and `AnthropicClientConfig`, so
  wrapper traces to the authenticated `collect_raw_data` route can carry an
  explicit key. `tracing.NewWithAPIKey` now falls back to `SPECIFIC_AI_API_KEY`
  when the key is empty, so existing env-var setups keep working.
- Triton inference requests send the API key as `Authorization: Bearer`
  (`WithAPIKey`, `SpecificAIAPIKey`, or `SPECIFIC_AI_API_KEY`). New
  `inference.NewClientWithAPIKey`; `inference.NewClient` keeps its signature
  and reads the env var.
- This changelog.

### Capabilities

| Capability | Supported |
| --- | --- |
| Platform automation — tasks, assets, trainings, models | Yes |
| Gateway inference — `WithBaseURL` | Yes |
| Direct Triton inference — `WithInferenceURL` | Yes (since v0.0.3) |
| Tracing of SpecificAI model calls — `WithTrace` | Yes |
| Logging of external (non-SpecificAI) model calls — `LogClassification` / `LogSummarization` / `LogEntityRecognition` | Yes |
| Task types — classification, NER, generation | Yes |
| OpenAI and Anthropic wrappers | Yes |
| Session-cookie auth — `WithSessionCookie` | Yes |
| Automatic base-model selection — empty `BaseModelName` | **Yes — first release with it** |
| Published to the Go module proxy | Yes |

v0.1.0 is the first release that CI publishes and tags, from the version in this
heading. This repository's `.github/workflows/build.yml` now only builds and tests:
it no longer tags a patch release on every push to `main`, which would have
released each version twice.

## [v0.0.4] - 2026-06-22

Documentation and import-path corrections only; no behaviour change from v0.0.3.

### Fixed

- `INSTALL.md` and `integration_test.go` referenced the old module paths
  (`github.com/specific-ai-org/specificai-go-sdk` and
  `github.com/optune-ai/optune/go-sdk`). Both now use
  `github.com/marketplace-specificai/go-specific-ai-sdk`, so copy-pasted
  `go get` and import lines resolve.

### Capabilities

| Capability | Supported |
| --- | --- |
| Platform automation — tasks, assets, trainings, models | Yes |
| Gateway inference — `WithBaseURL` | Yes |
| Direct Triton inference — `WithInferenceURL` | Yes |
| Tracing of SpecificAI model calls — `WithTrace` | Yes |
| Logging of external (non-SpecificAI) model calls | Yes |
| Task types — classification, NER, generation | Yes |
| OpenAI and Anthropic wrappers | Yes |
| Session-cookie auth — `WithSessionCookie` | Yes |
| Published to the Go module proxy | Yes — current `@latest` |

## [v0.0.3] - 2026-06-22

The release that gave Go customers direct-Triton inference. This is the
capability the Python and JS SDKs still owe their users.

### Added

- `WithInferenceURL` — direct Triton inference, bypassing the gateway. When
  unset, the SDK derives `{gatewayRoot}/public/triton` from `WithBaseURL`.
- `LogClassification`, `LogSummarization`, and `LogEntityRecognition` for
  recording external (non-SpecificAI) model calls into the platform, plus the
  `examples/log` example.
- `INSTALL.md`, and integration tests for the client, inference, and HTTP layers.
- CI workflow (`.github/workflows/build.yml`) with the auto patch-bump publish
  job.

### Capabilities

| Capability | Supported |
| --- | --- |
| Platform automation — tasks, assets, trainings, models | Yes |
| Gateway inference — `WithBaseURL` | Yes |
| Direct Triton inference — `WithInferenceURL` | **Yes — first release with it** |
| Tracing of SpecificAI model calls — `WithTrace` | Yes |
| Logging of external (non-SpecificAI) model calls | **Yes — first release with it** |
| Task types — classification, NER, generation | Yes |
| OpenAI and Anthropic wrappers | Yes |
| Session-cookie auth — `WithSessionCookie` | Yes |
| Published to the Go module proxy | Yes |

## [v0.0.2] - 2026-06-18

### Added

- `publish.sh`, the manual release script still used to cut versions today.

### Capabilities

Identical to v0.0.1 — no library code changed.

## [v0.0.1] - 2026-06-18

First published release, cut from the branch behind PR #2126 before it merged.

### Added

- Unified `Client` with functional options (`WithBaseURL`, `WithAPIKey`,
  `WithTimeout`, `WithSessionCookie`, `WithTrace`).
- Platform managers: tasks, assets, trainings, models.
- Gateway inference through `{gatewayRoot}/public/triton`, with classification,
  NER, and generation response parsing.
- Async tracing collector, and OpenAI and Anthropic wrappers.

### Capabilities

| Capability | Supported |
| --- | --- |
| Platform automation — tasks, assets, trainings, models | Yes |
| Gateway inference — `WithBaseURL` | Yes |
| Direct Triton inference — `WithInferenceURL` | **No — added in v0.0.3** |
| Tracing of SpecificAI model calls — `WithTrace` | Yes |
| Logging of external (non-SpecificAI) model calls | **No — added in v0.0.3** |
| Task types — classification, NER, generation | Yes |
| OpenAI and Anthropic wrappers | Yes |
| Session-cookie auth — `WithSessionCookie` | Yes |
| Published to the Go module proxy | Yes |
