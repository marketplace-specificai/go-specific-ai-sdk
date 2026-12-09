package harness

import (
	"context"
	"encoding/json"
	"fmt"
	"iter"
	"log/slog"
	"strings"
	"sync"
)

// Conversation keeps the message history; every Send runs the harness on top of it.
//
//	conv := h.Conversation(harness.WithFields(map[string]string{"channel": "email"}))
//	for event, err := range conv.Send(ctx, "Find a cheap restaurant in the north") {
//		if err != nil { ... }
//		fmt.Println(event.Type())
//	}
//	answer, err := conv.Ask(ctx, "Does it serve Thai food?")
type Conversation struct {
	loop           *loop
	logger         *slog.Logger
	fields         map[string]string
	mu             sync.Mutex
	history        []Message
	successful     int
	systemMessage  *string
	example        string
	warnedUnfilled bool
}

// ConversationOption configures Harness.Conversation.
type ConversationOption func(*Conversation)

// WithFields sets the values of the system prompt's {{field}} tokens, such as
// {"channel": "email"}: the dataset fields the platform fills per row.
// {{example}} defaults to the conversation's first message. A token with no
// value stays as written, with a warning.
func WithFields(fields map[string]string) ConversationOption {
	return func(c *Conversation) { c.fields = fields }
}

// ReplaceSystemPrompt uses systemPrompt instead of the contract's system
// prompt (and its enriched prompt) for this conversation, from the next Send
// on. injectHints appends the contract's injected hints, as the platform does
// to its prompt. Its {{field}} tokens are filled like the contract's. It also replaces the system message of a conversation already
// under way, and survives Reset.
func (c *Conversation) ReplaceSystemPrompt(systemPrompt string, injectHints bool) {
	var hints []string
	if injectHints {
		hints = c.loop.contract.InjectedHints
	}
	message := appendHints(systemPrompt, hints)
	c.mu.Lock()
	defer c.mu.Unlock()
	c.systemMessage = &message
	if len(c.history) > 0 {
		c.history[0] = Message{Role: "system", Content: c.render(message)}
	}
}

// Send runs the harness on message and yields each event as it happens; the
// last one is *FinalAnswer. A model failure is yielded as an error wrapping
// ErrModel and ends the sequence. Stopping the iteration early leaves the
// history unchanged. The first Send of a conversation fills the system
// prompt's {{example}} with message, unless WithFields has an "example".
func (c *Conversation) Send(ctx context.Context, message string) iter.Seq2[Event, error] {
	c.mu.Lock()
	history := append([]Message(nil), c.history...)
	successful := c.successful
	var systemMessage string
	if len(history) == 0 {
		c.example = message
		if example, ok := c.fields[exampleField]; ok {
			c.example = example
		}
		template := c.loop.contract.SystemMessage()
		if c.systemMessage != nil {
			template = *c.systemMessage
		}
		systemMessage = c.render(template)
	}
	c.mu.Unlock()
	return c.loop.run(ctx, history, successful, systemMessage, message, func(messages []Message, successfulCalls int) {
		c.mu.Lock()
		c.history = messages
		c.successful = successfulCalls
		c.mu.Unlock()
	})
}

// Ask is Send without the events: it runs to the end and returns the final answer.
func (c *Conversation) Ask(ctx context.Context, message string) (*FinalAnswer, error) {
	for event, err := range c.Send(ctx, message) {
		if err != nil {
			return nil, err
		}
		if final, ok := event.(*FinalAnswer); ok {
			return final, nil
		}
	}
	return nil, fmt.Errorf("%w: the conversation ended without a final answer", ErrModel)
}

// Messages returns a copy of the OpenAI-format history: system prompt, user
// turns, tool calls and observations.
func (c *Conversation) Messages() []Message {
	c.mu.Lock()
	defer c.mu.Unlock()
	data, _ := json.Marshal(c.history)
	var out []Message
	_ = json.Unmarshal(data, &out)
	if out == nil {
		out = []Message{}
	}
	return out
}

// Reset forgets the history; the next Send starts a new conversation.
func (c *Conversation) Reset() {
	c.mu.Lock()
	c.history = nil
	c.successful = 0
	c.mu.Unlock()
}

// render fills template's {{field}} tokens; the caller holds c.mu.
func (c *Conversation) render(template string) string {
	rendered := renderSystemPrompt(template, c.example, c.fields)
	if missing := unfilledFields(rendered); len(missing) > 0 && !c.warnedUnfilled {
		c.warnedUnfilled = true
		c.logger.Warn("The system prompt has fields with no value: " + strings.Join(missing, ", ") +
			". Pass them with harness.WithFields.")
	}
	return rendered
}
