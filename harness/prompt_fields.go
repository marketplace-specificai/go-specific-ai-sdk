package harness

import (
	"regexp"
	"slices"
	"strings"
)

const exampleField = "example"

var fieldToken = regexp.MustCompile(`\{\{([^}]+)\}\}`)

// renderSystemPrompt fills the system prompt's {{field}} tokens the way the
// platform does (optuneutils.llm_tools.llm_message.render_system_prompt):
// {{example}} becomes example and each {{key}} of fields its value; other
// tokens stay as written.
func renderSystemPrompt(systemPrompt, example string, fields map[string]string) string {
	text := strings.TrimSpace(systemPrompt)
	if text == "" {
		return ""
	}
	text = strings.ReplaceAll(text, "{{"+exampleField+"}}", example)
	for key, value := range fields {
		text = strings.ReplaceAll(text, "{{"+key+"}}", value)
	}
	return text
}

// unfilledFields returns the sorted names of the {{field}} tokens left in text.
func unfilledFields(text string) []string {
	names := []string{}
	for _, match := range fieldToken.FindAllStringSubmatch(text, -1) {
		if name := strings.TrimSpace(match[1]); !slices.Contains(names, name) {
			names = append(names, name)
		}
	}
	slices.Sort(names)
	return names
}
