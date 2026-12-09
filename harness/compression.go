package harness

// A port of optuneutils.trajectory_generation.context_compression: once the
// conversation passes a character budget, older tool observations are shortened.

const (
	digestSuffix   = "... (compressed)"
	digestMaxChars = 100
)

func messageChars(m Message) int {
	total := pyLen(m.Content)
	for _, tc := range m.ToolCalls {
		total += pyLen(tc.Function.Name) + pyLen(tc.Function.Arguments)
	}
	return total
}

func shouldCompress(messages []Message, charBudget int) bool {
	total := 0
	for _, m := range messages {
		total += messageChars(m)
	}
	return total > charBudget
}

func lastBatchSize(messages []Message) int {
	i := len(messages) - 1
	for i >= 2 && messages[i].Role == "tool" {
		i--
	}
	toolCount := len(messages) - 1 - i
	if toolCount == 0 {
		return 0
	}
	return toolCount + 1
}

// compressHistory digests tool observations between the first user message and the recent tail.
func compressHistory(messages []Message, keepRecent int) []Message {
	effective := max(keepRecent, lastBatchSize(messages))
	if len(messages) <= 2+effective {
		return messages
	}
	out := make([]Message, 0, len(messages))
	out = append(out, messages[:2]...)
	for _, m := range messages[2 : len(messages)-effective] {
		if m.Role == "tool" {
			m.Content = digest(m.Content)
		}
		out = append(out, m)
	}
	return append(out, messages[len(messages)-effective:]...)
}

func digest(content string) string {
	if pyLen(content) <= digestMaxChars+pyLen(digestSuffix) {
		return content
	}
	return pySlice(content, 0, digestMaxChars) + digestSuffix
}
