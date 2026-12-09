package harness

import (
	"encoding/json"
	"strings"
)

// extractFinalAnswer and extractReasoning port
// optuneutils.trajectory_generation.answer_extraction. parseTextToolCalls ports
// the platform vLLM's specificai_tool_parser: a trained model writes its tool
// calls as bare JSON (or <tool_call> tags) in the message text, and a stock vLLM
// returns that as plain content.

var (
	fenceRe       = pyRegexp("(?s)^```[a-zA-Z0-9]*\\s*(.*?)\\s*```$")
	answerKeyRe   = pyRegexp(`"answer"\s*:\s*"((?:[^"\\]|\\.)*)"`)
	toolCallTagRe = pyRegexp(`(?s)<tool_call>\s*(.*?)\s*</tool_call>`)
)

// balancedObjects yields the balanced top-level {...} substrings (brace-matched, string-aware).
func balancedObjects(text string) []string {
	var out []string
	depth, start := 0, -1
	inStr, esc := false, false
	for i := 0; i < len(text); i++ {
		ch := text[i]
		if inStr {
			switch {
			case esc:
				esc = false
			case ch == '\\':
				esc = true
			case ch == '"':
				inStr = false
			}
			continue
		}
		switch {
		case ch == '"':
			inStr = true
		case ch == '{':
			if depth == 0 {
				start = i
			}
			depth++
		case ch == '}' && depth > 0:
			depth--
			if depth == 0 && start >= 0 {
				out = append(out, text[start:i+1])
			}
		}
	}
	return out
}

func stripFence(text string) string {
	if m := fenceRe.FindStringSubmatch(text); m != nil {
		return pyStrip(m[1])
	}
	return text
}

func answerArgs(candidate string) *object {
	parsed, err := parseJSON(candidate)
	if err != nil {
		return nil
	}
	obj, ok := parsed.(*object)
	if !ok {
		return nil
	}
	if args, ok := objectField(obj, "args").(*object); ok {
		return args
	}
	return obj
}

// extractFinalAnswer recovers a bare answer from a free-text final turn.
func extractFinalAnswer(text string) string {
	if text == "" {
		return ""
	}
	cleaned := stripFence(pyStrip(text))
	for _, candidate := range balancedObjects(cleaned) {
		if args := answerArgs(candidate); args != nil {
			if answer, ok := args.get("answer"); ok {
				return pyStrip(pyStr(answer))
			}
		}
	}
	if m := answerKeyRe.FindStringSubmatch(cleaned); m != nil {
		var decoded string
		if err := json.Unmarshal([]byte(`"`+m[1]+`"`), &decoded); err == nil {
			return pyStrip(decoded)
		}
		return pyStrip(m[1])
	}
	return cleaned
}

// extractReasoning recovers the reasoning from a free-text final turn.
func extractReasoning(text string) string {
	if text == "" {
		return ""
	}
	cleaned := stripFence(pyStrip(text))
	for _, candidate := range balancedObjects(cleaned) {
		if args := answerArgs(candidate); args != nil {
			if reasoning, ok := args.get("reasoning"); ok {
				return pyStrip(pyStr(reasoning))
			}
		}
	}
	// re.sub(r"\{.*\}", "", cleaned, flags=re.DOTALL): from the first { to the last }.
	open := strings.Index(cleaned, "{")
	closing := strings.LastIndex(cleaned, "}")
	if open >= 0 && closing > open {
		return pyStrip(cleaned[:open] + cleaned[closing+1:])
	}
	return ""
}

// textCall is a tool call found in text; arguments is whatever the model wrote.
type textCall struct {
	name      string
	arguments any
}

// asCall reads {"name", "arguments"}, unwrapping an OpenAI {"function": ...} envelope.
func asCall(candidate any) (textCall, bool) {
	obj, ok := candidate.(*object)
	if !ok {
		return textCall{}, false
	}
	if fn, ok := objectField(obj, "function").(*object); ok {
		_, fnHasName := fn.get("name")
		_, hasName := obj.get("name")
		if fnHasName && !hasName {
			merged := obj.clone()
			for _, k := range fn.keys {
				merged.set(k, fn.vals[k])
			}
			obj = merged
		}
	}
	name, ok := objectField(obj, "name").(string)
	if !ok || pyStrip(name) == "" {
		return textCall{}, false
	}
	return textCall{name: pyStrip(name), arguments: objectField(obj, "arguments")}, true
}

// parseTextToolCalls returns the tool calls written in content and the text before them.
//
// <tool_call> blocks win; otherwise a bare JSON object counts only when its name
// is an offered tool, because prose can contain JSON too. With no offered tools
// nothing is a call.
func parseTextToolCalls(content string, offered map[string]bool) ([]textCall, string) {
	if len(offered) == 0 || content == "" {
		return nil, content
	}
	var tagged []textCall
	for _, m := range toolCallTagRe.FindAllStringSubmatch(content, -1) {
		parsed, err := parseJSON(m[1])
		if err != nil {
			continue
		}
		if call, ok := asCall(parsed); ok {
			tagged = append(tagged, call)
		}
	}
	if len(tagged) > 0 {
		return tagged, content[:strings.Index(content, "<tool_call>")]
	}

	var bare []textCall
	firstStart := -1
	for index := 0; index < len(content); {
		rel := strings.IndexByte(content[index:], '{')
		if rel < 0 {
			break
		}
		start := index + rel
		parsed, end, err := rawDecode(content, start)
		if err != nil {
			index = start + 1
			continue
		}
		index = end
		call, ok := asCall(parsed)
		if !ok || !offered[call.name] {
			continue
		}
		if firstStart < 0 {
			firstStart = start
		}
		bare = append(bare, call)
	}
	if len(bare) == 0 {
		return nil, content
	}
	return bare, pyStrip(content[:firstStart])
}

// parseArguments turns tool-call arguments into an object; anything unparsable becomes {}, as on the platform.
func parseArguments(raw any) *object {
	if s, ok := raw.(string); ok {
		if pyStrip(s) == "" {
			return newObject()
		}
		parsed, err := parseJSON(s)
		if err != nil {
			return newObject()
		}
		raw = parsed
	}
	if obj, ok := raw.(*object); ok {
		return obj
	}
	return newObject()
}

// rawArguments is the argument string to keep in the history for arguments the model wrote.
func rawArguments(arguments any) string {
	switch t := arguments.(type) {
	case string:
		return t
	case nil:
		return "{}"
	default:
		return pyDumps(t, false, false)
	}
}
