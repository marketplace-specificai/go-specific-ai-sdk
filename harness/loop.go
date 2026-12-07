package harness

import (
	"context"
	"encoding/json"
	"iter"
	"strings"
)

// The ReAct loop (reason, call a tool, observe, repeat until final_answer).
//
// It behaves as optuneutils.trajectory_generation.react_loop does in the
// platform's agentic evaluation, so the model meets the same nudges, limits and
// observation formatting it was trained and scored with. It differs only where
// an SDK has to: it yields events as they happen, continues an existing
// conversation (where a tool call that succeeded for an earlier message counts,
// so a follow-up may answer from it), and returns model errors instead of
// answering with them.

// runState is per-Send bookkeeping, reset for every user message, except
// successfulCalls, which spans the conversation.
type runState struct {
	successfulCalls        int
	seenCalls              map[string]int
	failedDispatches       map[string]int
	recoveryRetries        map[string]int
	priorObservations      []string
	reasoningRetries       int
	mustCallToolRejections int
}

func callKey(toolName string, arguments *object) string {
	return toolName + ":" + strings.TrimSpace(strings.Join(strings.Fields(pyDumps(arguments, true, true)), " "))
}

type loop struct {
	model    ChatModel
	contract *Contract
	tools    *registry
	index    toolSchemaIndex
}

// run answers userMessage on top of history, which systemMessage opens when it
// is empty. successfulCalls are the tool calls that already succeeded in
// history. commit receives the new history and count once the run finishes, so
// a run abandoned midway leaves the conversation as it was.
func (l *loop) run(ctx context.Context, history []Message, successfulCalls int, systemMessage, userMessage string, commit func([]Message, int)) iter.Seq2[Event, error] {
	return func(yield func(Event, error) bool) {
		c := l.contract
		schemas := l.tools.schemas
		allTools := append(append([]json.RawMessage(nil), schemas...), finalAnswerTool)
		rules := c.Reasoning
		messages := append([]Message(nil), history...)
		if len(messages) == 0 {
			messages = []Message{{Role: "system", Content: systemMessage}}
		}
		messages = append(messages, Message{Role: "user", Content: userMessage})
		state := &runState{successfulCalls: successfulCalls, seenCalls: map[string]int{}, failedDispatches: map[string]int{}, recoveryRetries: map[string]int{}}
		var final *FinalAnswer
		turn := 0

		callModel := func() (*ChatReply, []ToolCall, bool) {
			reply, err := l.model.Chat(ctx, messages, allTools, c.MaxOutputTokens)
			if err != nil {
				yield(nil, err)
				return nil, nil, false
			}
			calls := normalizeCalls(reply.ToolCalls)
			return reply, calls, yield(&AssistantTurn{Turn: turn, Content: reply.Content, ToolCalls: calls}, nil)
		}

	turns:
		for turn < c.MaxTurns {
			turn++
			if c.EnableCompression && shouldCompress(messages, c.CompressionThreshold) {
				messages = compressHistory(messages, c.KeepRecentTurns)
			}
			reply, calls, ok := callModel()
			if !ok {
				return
			}

			if len(calls) == 0 {
				text := reply.Content
				if state.successfulCalls == 0 && len(schemas) > 0 {
					messages = append(messages, Message{Role: "assistant", Content: text}, Message{Role: "user", Content: mustCallToolTextNudge})
					if !yield(&Nudge{Turn: turn, Content: mustCallToolTextNudge}, nil) {
						return
					}
					continue
				}
				reasoning := extractReasoning(text)
				if c.EnforceReasoning && !reasoningOK(reasoning, rules) && state.reasoningRetries < rules.MaxRetries {
					state.reasoningRetries++
					nudge := reasoningRejectNudge(reasoning)
					messages = append(messages, Message{Role: "assistant", Content: text}, Message{Role: "user", Content: nudge})
					if !yield(&Nudge{Turn: turn, Content: nudge}, nil) {
						return
					}
					continue
				}
				if answer := extractFinalAnswer(text); answer != "" {
					messages = append(messages, Message{Role: "assistant", Content: text})
					final = &FinalAnswer{Answer: answer, Reasoning: reasoning, Reason: StopText, Turns: turn}
				}
				break
			}

			messages = append(messages, assistantMessage(reply.Content, calls))
			for _, call := range calls {
				arguments := parseArguments(call.RawArguments)

				if call.Name == FinalAnswerToolName {
					reasoning := pyStrip(pyStr(defaultEmpty(arguments, "reasoning")))
					answer := pyStrip(pyStr(defaultEmpty(arguments, "answer")))
					rejection := ""
					if state.successfulCalls == 0 && len(schemas) > 0 && state.mustCallToolRejections < maxMustCallToolRejections {
						state.mustCallToolRejections++
						rejection = mustCallToolFinalNudge
					} else if c.EnforceReasoning && !reasoningOK(reasoning, rules) && state.reasoningRetries < rules.MaxRetries {
						state.reasoningRetries++
						rejection = reasoningRejectNudge(reasoning)
					}
					if rejection != "" {
						messages = append(messages, Message{Role: "tool", ToolCallID: call.ID, Content: rejection})
						if !yield(&ToolResult{Turn: turn, CallID: call.ID, Name: call.Name, Arguments: call.Arguments, Output: rejection}, nil) {
							return
						}
						continue
					}
					messages = append(messages, Message{Role: "tool", ToolCallID: call.ID, Content: "OK"})
					// As on the platform, an empty answer ends this batch of calls but not the run.
					if answer != "" {
						final = &FinalAnswer{Answer: answer, Reasoning: reasoning, Reason: StopFinalAnswer, Turns: turn}
					}
					break
				}

				if c.EnableAutoRetry {
					if corrected := autoCorrectArguments(call.Name, arguments, l.index); corrected != nil {
						arguments = corrected
					}
				}
				plainArgs := toPlain(arguments).(map[string]any)
				key := callKey(call.Name, arguments)

				blocked := ""
				if state.seenCalls[key] >= 1 {
					blocked = duplicateCallNudge(call.Name)
				} else if state.failedDispatches[key] > c.MaxRecoveryRetries {
					blocked = repeatedFailureNudge(call.Name)
				}
				if blocked != "" {
					messages = append(messages, Message{Role: "tool", ToolCallID: call.ID, Content: blocked})
					if !yield(&ToolResult{Turn: turn, CallID: call.ID, Name: call.Name, Arguments: plainArgs, Output: blocked}, nil) {
						return
					}
					continue
				}

				output, ok, raw := l.execute(ctx, call.Name, arguments, state, key)
				messages = append(messages, Message{Role: "tool", ToolCallID: call.ID, Content: output})
				result := &ToolResult{Turn: turn, CallID: call.ID, Name: call.Name, Arguments: plainArgs, Output: output, OK: ok, Executed: true, RawOutput: &raw}
				if !yield(result, nil) {
					return
				}
			}
			if final != nil {
				break turns
			}
		}

		if final == nil && (state.successfulCalls > 0 || len(schemas) == 0) {
			messages = append(messages, Message{Role: "user", Content: endOfBudgetCoda})
			if !yield(&Nudge{Turn: turn, Content: endOfBudgetCoda}, nil) {
				return
			}
			if c.EnableCompression && shouldCompress(messages, c.CompressionThreshold) {
				coda := messages[len(messages)-1]
				messages = append(compressHistory(messages[:len(messages)-1], c.KeepRecentTurns), coda)
			}
			turn++
			reply, calls, ok := callModel()
			if !ok {
				return
			}
			messages = append(messages, assistantMessage(reply.Content, calls))
			final = codaAnswer(reply.Content, calls, turn)
		}

		if final == nil {
			final = &FinalAnswer{Reason: StopExhausted, Turns: turn}
		}
		commit(messages, state.successfulCalls)
		yield(final, nil)
	}
}

// normalizeCalls fills Arguments from RawArguments (or RawArguments from Arguments).
func normalizeCalls(calls []ToolCall) []ToolCall {
	out := make([]ToolCall, len(calls))
	for i, call := range calls {
		if call.RawArguments == "" {
			if call.Arguments != nil {
				call.RawArguments = pyDumps(fromPlain(call.Arguments), false, false)
			} else {
				call.RawArguments = "{}"
			}
		}
		call.Arguments = toPlain(parseArguments(call.RawArguments)).(map[string]any)
		out[i] = call
	}
	return out
}

func assistantMessage(content string, calls []ToolCall) Message {
	m := Message{Role: "assistant", Content: content}
	for _, call := range calls {
		m.ToolCalls = append(m.ToolCalls, MessageToolCall{
			ID: call.ID, Type: "function", Function: MessageFunction{Name: call.Name, Arguments: call.RawArguments},
		})
	}
	return m
}

func defaultEmpty(arguments *object, key string) any {
	if v, ok := arguments.get(key); ok {
		return v
	}
	return ""
}

// execute runs one tool call and turns its result into the observation the model sees.
func (l *loop) execute(ctx context.Context, name string, arguments *object, state *runState, key string) (string, bool, string) {
	c := l.contract
	raw, err := l.tools.call(ctx, name, json.RawMessage(pyDumps(arguments, false, false)))
	if err != nil {
		raw = "ERROR: " + err.Error()
	}
	budget := c.ObservationBudget
	if strings.HasPrefix(raw, "ERROR:") {
		state.failedDispatches[key]++
		if c.EnableRecovery {
			errorDisplay := truncateObservation(raw, budget)
			retries := state.recoveryRetries[key]
			if retries < c.MaxRecoveryRetries {
				if category := classifyError(errorDisplay); category != "" {
					if nudge := buildRecoveryNudge(category, name, arguments, l.index, state.priorObservations); nudge != "" {
						state.recoveryRetries[key] = retries + 1
						return errorDisplay + "\n\n" + nudge, false, raw
					}
				}
			}
		}
		return truncateObservation(raw, budget), false, raw
	}

	empty := c.EnableRecovery && isEmptyObservation(raw)
	var result string
	if c.EnableSimplification {
		result = simplifyObservation(raw, budget)
	} else {
		result = truncateObservation(raw, budget)
	}
	state.seenCalls[key]++
	state.successfulCalls++
	output := result
	if empty {
		if nudge := buildEmptyResultNudge(name, arguments, l.index, state.priorObservations); nudge != "" {
			output = result + "\n\n" + nudge
		}
	}
	state.priorObservations = append(state.priorObservations, result)
	return output, true, raw
}

func codaAnswer(content string, calls []ToolCall, turn int) *FinalAnswer {
	var answer, reasoning string
	if len(calls) > 0 {
		found := false
		for _, call := range calls {
			if call.Name == FinalAnswerToolName {
				arguments := parseArguments(call.RawArguments)
				answer = pyStrip(pyStr(defaultEmpty(arguments, "answer")))
				reasoning = pyStrip(pyStr(defaultEmpty(arguments, "reasoning")))
				found = true
				break
			}
		}
		if !found {
			return nil
		}
	} else {
		answer = extractFinalAnswer(content)
		reasoning = extractReasoning(content)
	}
	if answer == "" {
		return nil
	}
	return &FinalAnswer{Answer: answer, Reasoning: reasoning, Reason: StopCoda, Turns: turn}
}
